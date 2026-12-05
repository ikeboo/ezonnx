from types import SimpleNamespace

import numpy as np
import pytest

from ezonnx import DepthResult, MoGe3
from ezonnx.models._moge3_geometry import restore_geometry, voxel_feed


def test_dynamic_grid_and_refinement(monkeypatch):
    stages, seen = [], []

    def base(_, feed):
        b, c, height, width = feed["image"].shape
        assert (b, c) == (1, 3)
        np.testing.assert_allclose(feed["image"][0, :, 0, 0], [191 / 255, 0, 63 / 255])
        assert feed["aspect_ratio"].item() == 1.5
        stages.append((width, height))
        h, w = height // 14, width // 14
        logits = np.ones((1, 1, 16 * h, 16 * w), np.float32)
        logits[..., :8] = -1
        return (
            np.zeros((1, 4, h, w), np.float32),
            np.zeros((1, 3, 16 * h, 16 * w), np.float32),
            logits,
            np.ones((1, 3, 16 * h, 16 * w), np.float32),
            np.array([2.], dtype=np.float32),
        )

    def refinement(_, feed):
        seen.append(feed["feats"].copy())
        return [np.full((len(feed["feats"]), 1), .125, np.float32)]

    def load(self, repo, filename, **kw):
        assert repo == "bukuroo/MoGe3-ONNX"
        if filename == "moge3_vitl_base.onnx":
            assert kw["data"] is True
            return SimpleNamespace(run=base)
        assert filename == "moge3_vitl_refiner.onnx"
        return SimpleNamespace(run=refinement)

    monkeypatch.setattr(MoGe3, "_download_and_compile", load)
    model = MoGe3()
    image = np.full((20, 30, 3), [63, 0, 191], np.uint8)
    image[10:] = [17, 127, 231]
    coarse = model(image, iteration=0, size=(31, 45))
    assert model._refiner is None
    fine = model(image, iteration=2, size=(42, 28))
    assert stages == [(28, 42), (42, 28)]
    assert len(seen) == 2
    np.testing.assert_allclose(seen[1][:, 2], 0.125)
    assert isinstance(fine, DepthResult)
    assert fine.depth.shape == coarse.depth.shape == image.shape[:2]
    valid_depth = fine.depth[fine.mask]
    np.testing.assert_allclose(valid_depth, 2 * np.exp(.25), atol=1e-6)
    np.testing.assert_allclose(valid_depth * fine.inverse_depth[fine.mask], 1)
    assert fine.visualized_img.shape == image.shape
    assert fine.point_map.shape == image.shape
    assert not fine.mask.all()
    assert np.isposinf(fine.point_map[~fine.mask]).all()
    np.testing.assert_array_equal(fine.point_map[..., 2], fine.depth)
    np.testing.assert_array_equal(fine.points, fine.point_map[fine.mask] * [1, -1, -1])
    np.testing.assert_array_equal(fine.colors, image[fine.mask])
    assert fine.colors.dtype == np.uint8
    for bad in (-1, True, 1.5):
        with pytest.raises(ValueError, match="iteration"):
            model(image, iteration=bad)
    for bad in ((0, 42), (42,), (28, 42.5)):
        with pytest.raises(ValueError, match="size"):
            model(image, size=bad)


def test_sparse_neighbors_pool_and_encoder_alignment():
    coords = np.zeros((16, 32, 3), np.float32)
    coords[0, 1, 2] = 3 / 256
    feed = voxel_feed(coords, np.ones((1, 2, 1, 2), np.float32))
    count = len(feed["feats"])
    assert feed["neighbors0"][0, 13] == 0  # self
    assert feed["neighbors0"][0, 16] == count  # right pixel's z is not adjacent
    assert feed["neighbors0"][0, 22] == 32  # pixel directly below
    assert feed["neighbors0"][31, 16] == count  # right boundary must not wrap
    assert feed["parents0"][0] == feed["parents0"][32]
    assert feed["parents0"][0] != feed["parents0"][1]
    assert feed["counts0"].sum() == count
    np.testing.assert_array_equal(feed["encoder_index"], [0, 1])


def test_metric_depth_and_camera_intrinsics():
    width, height = 50, 40
    yy, xx = np.indices((height, width), dtype=np.float32)
    z = 1 + yy / height
    shift, focal, metric_scale = .2, 1.5, 2.
    uv = np.stack((2 * xx + 1 - width, 2 * yy + 1 - height), axis=-1) / np.hypot(
        width, height
    )
    coords = np.concatenate((uv * ((z + shift) / z / focal)[..., None],
                             np.log(z)[..., None]), axis=-1).astype(np.float32)
    logits = np.ones_like(z)
    logits[:, 0] = -1
    depth, inverse, points, _, mask, k = restore_geometry(
        coords, logits, np.ones_like(coords), metric_scale, (width, height)
    )
    assert not mask[:, 0].any()
    assert np.isinf(depth[:, 0]).all() and not inverse[:, 0].any()
    np.testing.assert_allclose(depth[mask], ((z + shift) * metric_scale)[mask], atol=1e-5)
    np.testing.assert_allclose(points[mask, 2], depth[mask])
    np.testing.assert_allclose(k[0, 0], focal * np.hypot(width, height) / (2 * width))
