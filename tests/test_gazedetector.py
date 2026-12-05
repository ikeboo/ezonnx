from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from ezonnx import GazeDetector, GazeResult
from ezonnx.models import gazedetector as gaze


def test_local_paths_and_default_model_names(monkeypatch):
    downloads, sessions = [], []

    def get_weights(repo, filename):
        downloads.append((repo, filename))
        return filename

    def session(path, **opts):
        sessions.append((path, opts["providers"]))
        return SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="in")])

    monkeypatch.setattr(gaze, "get_weights", get_weights)
    monkeypatch.setattr(gaze, "YuNet", lambda **kwargs: kwargs)
    monkeypatch.setattr(gaze.ort, "InferenceSession", session)
    model = GazeDetector(
        face_onnx_path="face",
        gaze_onnx_path="gaze",
        head_pose_onnx_path="pose",
        landmarks_onnx_path="landmarks",
        eye_state_onnx_path="eye",
        cuda=False,
    )
    assert not downloads
    assert model.face_detector["onnx_path"] == "face"
    assert [path for path, _ in sessions] == ["gaze", "pose", "landmarks", "eye"]
    assert all(providers == ["CPUExecutionProvider"] for _, providers in sessions)
    GazeDetector("default")
    assert downloads == [
        ("bukuroo/GazeDetector-ONNX", f"gazedetector_default_{role}.onnx")
        for role in ("gaze", "head-pose", "landmarks", "eye-state")
    ]


@pytest.mark.parametrize("threshold,expected", [(15.0, [True, False]), (1.0, [False, False])])
def test_faces_blink_and_camera_angle(tmp_path, threshold, expected):
    model = object.__new__(GazeDetector)
    model.camera_angle_threshold_deg = threshold
    model.head_input = model.eye_input = model.landmark_input = "in"
    model.face_detector = lambda _: SimpleNamespace(
        boxes=np.array([[20, 20, 100, 100], [110, 20, 190, 100]], dtype=np.float32),
        scores=np.array([0.95, 0.9], dtype=np.float32),
    )
    model.head_pose_model = SimpleNamespace(run=lambda *a: [np.array([[0.0]], np.float32)] * 3)
    points = np.zeros((35, 2), np.float32)
    points[:4] = [[0.57, 0.4], [0.72, 0.4], [0.28, 0.4], [0.43, 0.4]]
    model.landmarks_model = SimpleNamespace(run=lambda *a: [points[None].reshape(1, 70)])
    eye_states = iter([0.98, 0.99, 0.05, 0.95])

    def eye_infer(names, feed):
        assert feed["in"].shape == (1, 3, 32, 32)
        x = next(eye_states)
        return [np.array([1 - x, x], dtype=np.float32).reshape(1, 2, 1, 1)]

    calls = []

    def gaze_infer(names, feed):
        calls.append(feed)
        assert feed["left_eye_image"].shape == (1, 3, 60, 60)
        assert feed["right_eye_image"].shape == (1, 3, 60, 60)
        assert feed["head_pose_angles"].shape == (1, 3)
        np.testing.assert_array_equal(feed["left_eye_image"][0, :, 0, 0], [32, 64, 128])
        return [np.array([[0.1, 0, -1]], dtype=np.float32)]

    model.eye_state_model = SimpleNamespace(run=eye_infer)
    model.gaze_model = SimpleNamespace(run=gaze_infer)
    image = np.full((120, 200, 3), (32, 64, 128), dtype=np.uint8)
    path = str(tmp_path / "sample.png")
    assert cv2.imwrite(path, image)
    result = model(path)
    assert isinstance(result, GazeResult)
    assert len(calls) == 1 and result.valid.tolist() == [True, False]
    assert result.looking_at_camera.tolist() == expected
    assert 5.6 < result.camera_angle_deg[0] < 5.8
    assert result.eye_centers[0, 0, 0] > result.eye_centers[0, 1, 0]
    assert np.isnan(result.gaze_vectors[1]).all()
    assert np.isclose(np.linalg.norm(result.gaze_vectors[0]), 1)
    assert result.visualized_img.shape == image.shape
    assert np.any(result.visualized_img != result.original_img)
    np.testing.assert_array_equal(result.original_img, image)


def test_no_faces_and_invalid_gaze():
    model = object.__new__(GazeDetector)
    model.face_detector = lambda _: SimpleNamespace(
        boxes=np.empty((0, 4), dtype=np.float32), scores=np.empty((0,), dtype=np.float32)
    )
    image = np.zeros((12, 30, 3), dtype=np.uint8)
    result = model(image)
    assert result.gaze_vectors.shape == (0, 3)
    assert result.eye_centers.shape == (0, 2, 2)
    np.testing.assert_array_equal(result.visualized_img, image)
    assert model._decode_gaze(np.zeros(3), 0) is None
    with pytest.raises(ValueError, match="BGR"):
        model(image[..., 0])


def test_large_eye_crop_is_area_resampled_before_normalization():
    eye = np.zeros((320, 320, 3), dtype=np.uint8)
    eye[::10] = (50, 100, 200)

    tensor = GazeDetector._preprocess(eye, size=32, eye_state=True)

    assert tensor.shape == (1, 3, 32, 32)
    expected = (np.array([5, 10, 20], dtype=np.float32) - 127) / 255
    np.testing.assert_allclose(tensor[0], np.broadcast_to(expected[:, None, None], (3, 32, 32)))
