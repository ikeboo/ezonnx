from types import SimpleNamespace

import numpy as np
import onnxruntime as ort

from ezonnx.data_classes.registered_point_cloud import PointCloudRegistrationResult
from ezonnx.models.rap import registration as rap_module


class _DummySession:
    def __init__(self, model_path: str, *args, **kwargs):
        self.model_path = model_path

    def get_inputs(self):
        if self.model_path.endswith(rap_module.HF_SPINNET_FILENAME):
            return [
                SimpleNamespace(name="pts"),
                SimpleNamespace(name="kpts"),
                SimpleNamespace(name="des_r"),
            ]
        return []

    def get_outputs(self):
        return [SimpleNamespace(name="features")]


def test_rap_downloads_models_from_hf_when_paths_are_not_provided(monkeypatch):
    download_calls: list[tuple[str, str]] = []

    def fake_get_weights(repo_id: str, filename: str) -> str:
        download_calls.append((repo_id, filename))
        return f"/tmp/{filename}"

    monkeypatch.setattr(rap_module, "get_weights", fake_get_weights)
    monkeypatch.setattr(ort, "InferenceSession", _DummySession)

    model = rap_module.RAP()

    assert download_calls == [
        (rap_module.HF_REPO_ID, rap_module.HF_FLOW_FILENAME),
        (rap_module.HF_REPO_ID, rap_module.HF_SPINNET_FILENAME),
    ]
    assert model._flow_sess.model_path.endswith(rap_module.HF_FLOW_FILENAME)
    assert model._spinnet is not None


def test_rap_returns_the_pose_in_the_first_clouds_frame(monkeypatch):
    monkeypatch.setattr(ort, "InferenceSession", _DummySession)
    model = rap_module.RAP(
        flow_onnx_path="flow.onnx", use_spinnet=False, refine=False,
        voxel_size=0.001, remove_outliers=False,
    )
    points = np.random.default_rng(7).uniform(-1, 1, size=(96, 3)).astype(np.float32)
    moving_rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    moving_offset = np.array([3, -2, 0.5])
    point_clouds = [points[:32], points @ moving_rotation.T + moving_offset]

    def predict(prepared):
        assert prepared["primary_idx"] == 1
        # The flow is free to place its prediction in an arbitrary shared frame.
        ref, moving = prepared["sampled_parts"]
        shared = np.concatenate((ref, (moving - moving_offset) @ moving_rotation))
        shared_rotation = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
        return (shared @ shared_rotation.T + [0.1, 0.5, -0.3]) / prepared["scale_val"]

    monkeypatch.setattr(model, "_run_flow_model", predict)
    result = model(input=point_clouds)

    assert isinstance(result, PointCloudRegistrationResult)
    np.testing.assert_array_equal(result.point_clouds[0], points[:32])
    np.testing.assert_array_equal(result.transforms[0], np.eye(4))
    np.testing.assert_allclose(result.point_clouds[1], points, atol=1e-6)
    np.testing.assert_allclose(result.transforms[1, :3, :3], moving_rotation.T, atol=1e-6)
    np.testing.assert_allclose(
        result.transforms[1, :3, 3], -moving_rotation.T @ moving_offset, atol=1e-6
    )


def test_rap_refines_indirectly_overlapping_clouds_and_preserves_disconnected_poses():
    rng = np.random.default_rng(5)
    left = rng.uniform(-1, 1, size=(96, 3))
    right = rng.uniform(-1, 1, size=(96, 3)) + [4, 0, 0]
    bridge = np.concatenate((left, right))
    disconnected = rng.uniform(-1, 1, size=(96, 3)) + [8, 3, 0]
    # The right cloud comes first in the input order, but it only overlaps the bridge.
    clouds = [left, right, bridge, disconnected]
    transforms = np.repeat(np.eye(4)[None], len(clouds), axis=0)
    transforms[1:, :3, 3] = [0.08, -0.04, 0.07]
    original = transforms.copy()

    rap_module.RAP._refine_poses(clouds, transforms, radius=0.25)

    np.testing.assert_array_equal(transforms[0], original[0])
    np.testing.assert_allclose(transforms[1], np.eye(4), atol=1e-6)
    np.testing.assert_allclose(transforms[2], np.eye(4), atol=1e-6)
    np.testing.assert_array_equal(transforms[3], original[3])


def test_rap_preprocess_helpers_are_torch_free():
    source = rap_module.RAP._voxel_downsample.__code__.co_names
    fps_source = rap_module.RAP._batched_fps_indices.__code__.co_names

    assert "torch" not in source
    assert "torch" not in fps_source
