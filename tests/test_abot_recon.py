from types import SimpleNamespace

import numpy as np
import pytest

from ezonnx import ABotRecon, ReconstructionResult
from ezonnx.models.abot_recon import _advance_cache, _rope_at


def _sessions(model, monkeypatch):
    history_lengths = []
    color = np.full((280, 504, 3), [1, 2, 3], np.uint8)
    local = np.broadcast_to(np.array([0, 0, 2], np.float32), color.shape)
    confidence = np.full(color.shape[:2], 0.9, np.float32)
    monkeypatch.setattr(model, "_preprocess", lambda img: (None, color, slice(7, 8)))
    relative = np.eye(4, dtype=np.float32)
    relative[0, 3] = 1

    def decoder(names, feed):
        history_lengths.append(feed["key"].shape[3])
        new = np.broadcast_to(np.float32(0), (18, 1, 16, 725, 64))
        return None, new, new

    def pose(names, feed):
        assert feed["history"].shape[1] <= 9
        return relative, np.zeros((1, feed["history"].shape[1] + 1, 512), np.float32)

    model._sessions = {
        "encoder": SimpleNamespace(run=lambda *_: [None]),
        "decoder": SimpleNamespace(run=decoder),
        "heads": SimpleNamespace(run=lambda *_: (local, confidence, object())),
        "pose": SimpleNamespace(run=pose),
    }
    return history_lengths


def test_reconstruct_translation_and_repeated_calls(monkeypatch, tmp_path):
    model = ABotRecon.__new__(ABotRecon)
    lengths = _sessions(model, monkeypatch)
    frame = np.zeros((10, 16, 3), np.uint8)
    result = model([frame, frame, frame], point_stride=504, confidence_threshold=0.8)
    assert isinstance(result, ReconstructionResult)
    np.testing.assert_array_equal(result.points, [[0, 0, 2], [1, 0, 2], [2, 0, 2]])
    np.testing.assert_array_equal(result.camera_poses[:, 0, 3], [0, 1, 2])
    np.testing.assert_array_equal(result.colors, [[1, 2, 3]] * 3)
    np.testing.assert_allclose(result.confidence, [0.9] * 3)
    empty = model(iter((frame, frame)), confidence_threshold=1.0)
    assert empty.points.shape == (0, 3)
    assert empty.camera_poses[0, 0, 3] == 0
    assert lengths == [0, 725, 1450, 0, 725]
    result.save_ply(tmp_path / "cloud.ply")
    header, data = (tmp_path / "cloud.ply").read_bytes().split(b"end_header\n")
    assert b"element vertex 3" in header
    assert len(data) == 45
    assert data[12:15] == b"\x01\x02\x03"


def test_preprocess_padding_channels_and_crop():
    model = ABotRecon.__new__(ABotRecon)
    wide = np.full((10, 50, 3), [40, 20, 10], dtype=np.uint8)
    tensor, rgb, valid = model._preprocess(wide)
    assert tensor.shape == (1, 3, 280, 504) and tensor.dtype == np.float32
    assert valid == slice(89, 190)
    np.testing.assert_array_equal(rgb[valid, 0], np.tile([10, 20, 40], (101, 1)))
    np.testing.assert_allclose(tensor[0, :, 0, 0], [0.485, 0.456, 0.406])
    _, rgb, valid = model._preprocess(wide.transpose(1, 0, 2))
    assert valid == slice(0, 280)
    np.testing.assert_array_equal(rgb[0, 0], [10, 20, 40])


def test_argument_validation():
    model = ABotRecon.__new__(ABotRecon)
    frame = np.zeros((10, 16, 3), np.uint8)
    for invalid in ("one.jpg", frame, [frame]):
        with pytest.raises(ValueError, match="two images"):
            model(invalid)
    with pytest.raises(ValueError, match="same height"):
        model([frame, frame[:5]])
    with pytest.raises(ValueError, match="point_stride"):
        model([frame, frame], point_stride=0)
    with pytest.raises(ValueError, match="confidence_threshold"):
        model([frame, frame], confidence_threshold=np.nan)


def test_cache_evicts_oldest_frame_and_temporal_positions_advance():
    cache = np.empty((1, 1, 1, 0, 1), dtype=np.float32)
    for i in range(15):
        cache = _advance_cache(cache, np.full((1, 1, 1, 2, 1), i), keep=20)
    np.testing.assert_array_equal(cache.ravel(), np.repeat(np.arange(4, 15), 2))
    cos, sin = _rope_at(12)
    assert cos.shape == sin.shape == (1, 1, 725, 32)
    np.testing.assert_allclose(cos[0, 0, 0, 0], np.cos(12), atol=1e-7)
    np.testing.assert_allclose(sin[0, 0, 0, 0], np.sin(12), atol=1e-7)
