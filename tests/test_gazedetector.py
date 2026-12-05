from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from ezonnx import GazeDetector, GazeResult
from ezonnx.models import _pinto_gaze as pinto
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
    for identifier, downloader in [
        ("qualcomm-eyegaze", "get_qualcomm_eyegaze_weights"),
        ("pinto", "get_pinto_gaze_weights"),
    ]:
        downloads.clear()
        sessions.clear()
        fetched = []
        monkeypatch.setattr(gaze, downloader, lambda: fetched.append(identifier) or identifier)
        GazeDetector(identifier)
        assert sessions[0][0] == identifier and fetched == [identifier]
        assert downloads == [
            ("bukuroo/GazeDetector-ONNX", f"gazedetector_default_{role}.onnx")
            for role in ("head-pose", "landmarks", "eye-state")
        ]
        downloads.clear()
        sessions.clear()
        GazeDetector(identifier, face_onnx_path="face", gaze_onnx_path="local",
                     head_pose_onnx_path="pose", landmarks_onnx_path="landmarks",
                     eye_state_onnx_path="eye")
        assert not downloads and sessions[0][0] == "local" and fetched == [identifier]


@pytest.mark.parametrize("identifier", ["default", "qualcomm-eyegaze", "pinto"])
@pytest.mark.parametrize("threshold,expected", [(15.0, [True, False]), (1.0, [False, False])])
def test_faces_blink_and_camera_angle(tmp_path, threshold, expected, identifier):
    model = object.__new__(GazeDetector)
    model.identifier = identifier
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
        if identifier == "qualcomm-eyegaze":
            assert names == ["gaze_pitchyaw"]
            assert feed["image"].shape == (1, 96, 160)
            yaw = np.arctan(0.1) * (-1 if len(calls) == 1 else 1)
            return [np.array([[0.0, yaw]], dtype=np.float32)]
        if identifier == "pinto":
            assert names == ["output"]
            tensor = feed["input"]
            assert tensor.shape == (1, 3, 160, 160) and tensor.flags.c_contiguous
            np.testing.assert_allclose(tensor[0, :, 80, 80],
                                       np.array([128, 64, 32]) / 127.5 - 1, atol=1e-7)
            mesh = np.zeros((2, 481, 3), dtype=np.float32)
            mesh[:, pinto._IRIS_RING, :] = [0.1, 0, -1]
            return [mesh.reshape(1, 962, 3)]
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
    assert len(calls) == (2 if identifier == "qualcomm-eyegaze" else 1)
    assert result.valid.tolist() == [True, False]
    assert result.gaze_vectors[0, 0] > 0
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

def test_qualcomm_eye_preprocessing_and_roll():
    from ezonnx.models._qualcomm_eyegaze import eye_vector, preprocess_eye

    eye = np.zeros((200, 200, 3), np.uint8)
    eye[40:160, 100:] = 255
    left = preprocess_eye(eye, right_eye=False)
    right = preprocess_eye(eye, right_eye=True)
    assert left.shape == (1, 96, 160) and left.dtype == np.float32
    np.testing.assert_array_equal(left[..., ::-1], right)
    assert left.min() == 0 and left.max() == 1
    assert left[0, 0, -1] == 1

    vector = eye_vector(np.array([0.2, -0.3]), right_eye=False)
    opposite = eye_vector(np.array([0.2, 0.3]), right_eye=True)
    np.testing.assert_allclose(vector, opposite)
    assert vector[0] > 0 and vector[1] < 0 and vector[2] > 0
    pitched, *_ = GazeDetector._camera_result(eye_vector([0, -0.3], right_eye=False), 90)
    assert pitched[1] < 0 and np.isclose(pitched[0], 0)


def test_qualcomm_bundle_cache(monkeypatch, tmp_path):
    from hashlib import sha256
    from io import BytesIO
    from pathlib import Path
    from zipfile import ZipFile

    from ezonnx.models import _qualcomm_eyegaze as qualcomm

    members = {"eyegaze.data": b"external", "eyegaze.onnx": b"graph"}
    bundle = BytesIO()
    with ZipFile(bundle, "w") as z:
        for name, payload in members.items():
            z.writestr(qualcomm._MEMBER_DIR + name, payload)

    calls = []

    def download(url, *, timeout):
        calls.append(url)
        return BytesIO(bundle.getvalue())

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(qualcomm, "_MEMBERS", {name: len(data) for name, data in members.items()})
    monkeypatch.setattr(qualcomm, "urlopen", download)
    monkeypatch.setattr(qualcomm, "_SHA256", "bad digest")
    with pytest.raises(ValueError, match="SHA-256"):
        qualcomm.get_qualcomm_eyegaze_weights()
    monkeypatch.setattr(qualcomm, "_SHA256", sha256(bundle.getvalue()).hexdigest())

    model = Path(qualcomm.get_qualcomm_eyegaze_weights())
    assert model.read_bytes() == members[model.name]
    data = model.with_name("eyegaze.data")
    assert data.read_bytes() == members[data.name]
    assert qualcomm.get_qualcomm_eyegaze_weights() == str(model)
    assert len(calls) == 2
    data.unlink()
    qualcomm.get_qualcomm_eyegaze_weights()
    assert len(calls) == 3 and data.read_bytes() == members[data.name]

def test_pinto_postprocess_matches_preview_axes_and_averages_angles():
    angles = np.radians([[10, 20], [30, -10]])
    yaw, pitch = angles.T
    vectors = np.stack([np.cos(pitch) * np.sin(yaw), np.sin(pitch),
                        np.cos(pitch) * np.cos(yaw)], axis=-1)
    mesh = np.zeros((2, 481, 3), dtype=np.float32)
    mesh[:, pinto._IRIS_RING, :] = vectors[:, None] * [1, -1, -1]
    mesh += np.array([[4, 5, 6], [7, 8, 9]])[:, None]
    vector = pinto.pinto_gaze_vector(mesh.reshape(1, 962, 3))
    _, degrees, _ = GazeDetector._camera_result(vector, 0)
    np.testing.assert_allclose(degrees, [20, 5], atol=1e-4)
    assert pinto.pinto_gaze_vector(np.zeros((1, 962, 3))) is None
    mesh[0, pinto._IRIS_RING[0], 0] = np.nan
    assert pinto.pinto_gaze_vector(mesh) is None


def test_pinto_weight_download_and_cache(monkeypatch, tmp_path):
    from hashlib import sha256
    from io import BytesIO
    from pathlib import Path

    content = b"test ONNX bytes"
    calls = []

    def download(url, *, timeout):
        calls.append(url)
        return BytesIO(content)

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(pinto, "_SIZE", len(content))
    monkeypatch.setattr(pinto, "_SHA256", "0" * 64)
    monkeypatch.setattr(pinto, "urlopen", download)
    with pytest.raises(ValueError, match="SHA-256"):
        pinto.get_pinto_gaze_weights()
    assert not list(tmp_path.rglob("*.onnx"))

    monkeypatch.setattr(pinto, "_SHA256", sha256(content).hexdigest())
    model_path = Path(pinto.get_pinto_gaze_weights())
    assert model_path.read_bytes() == content
    assert Path(pinto.get_pinto_gaze_weights()) == model_path
    assert calls == [pinto._URL, pinto._URL]
