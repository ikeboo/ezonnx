"""Adapter for the gaze graph released by PINTO0309/screen-eye-tracking."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import cv2
import numpy as np

_FILENAME = "gaze_Nx3x160x160.onnx"
_URL = f"https://github.com/PINTO0309/screen-eye-tracking/releases/download/onnx/{_FILENAME}"
_SIZE = 193596865
_SHA256 = "557b5c1b18aa73bd263b01a827a61de537a6fb9b8897723c9b0c94943b2a53dc"
_INPUT_SIZE = 160
# The published mesh has 481 vertices per eye; these mark the iris ring.
_IRIS_RING = [248, 252, 224, 228, 232, 236, 240, 244]


def get_pinto_gaze_weights() -> str:
    model = Path.home() / ".cache" / "ezonnx" / "pinto-gaze" / _SHA256[:12] / _FILENAME
    if model.is_file() and model.stat().st_size == _SIZE:
        return str(model)

    model.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=model.parent) as directory:
        partial = Path(directory) / _FILENAME
        digest = hashlib.sha256()
        written = 0
        with urlopen(_URL, timeout=60) as response, partial.open("wb") as dest:
            for data in iter(lambda: response.read(1024 * 1024), b""):
                written += len(data)
                if written > _SIZE:
                    raise ValueError("PINTO gaze download exceeds the expected file size.")
                dest.write(data)
                digest.update(data)
        if written != _SIZE or digest.hexdigest() != _SHA256:
            raise ValueError("PINTO gaze download failed its size or SHA-256 check.")
        partial.replace(model)
    return str(model)


def preprocess_pinto_gaze(
    image: np.ndarray, eye_centers: np.ndarray, face_width: float,
) -> np.ndarray:
    # Match the reference gaze crop (no roll alignment or selfie mirroring).
    # With RetinaFace, upstream uses the face width, not the head-equivalent width.
    center = eye_centers.mean(axis=0)
    distance = float(np.linalg.norm(eye_centers[0] - eye_centers[1]))
    scale = _INPUT_SIZE / max(1.0, face_width, 1.5 * distance)
    matrix = np.eye(2, 3, dtype=np.float32) * scale
    matrix[:, 2] = _INPUT_SIZE / 2 - center * scale
    crop = cv2.warpAffine(image, matrix, (_INPUT_SIZE, _INPUT_SIZE))
    tensor = crop[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32, order="C")
    return (tensor / 255.0 - 0.5) / 0.5


def pinto_gaze_vector(output: np.ndarray) -> np.ndarray | None:
    """Recover both eye directions and fuse angles as in the upstream preview.

    The crop is a uniform scale and translation, which do not change
    iris-to-eye-center angles, so the mesh need not be mapped back to pixels.
    """
    meshes = np.asarray(output, dtype=np.float32).reshape(2, 481, 3)
    delta = meshes[:, _IRIS_RING].mean(axis=1) - meshes[:, :32].mean(axis=1)
    if not np.isfinite(delta).all() or np.any(np.linalg.norm(delta, axis=1) <= 1e-6):
        return None
    x, y, z = (delta * np.array([1, -1, -1], dtype=np.float32)).T
    yaw = np.arctan2(x, z).mean()
    pitch = np.arctan2(y, np.hypot(x, z)).mean()
    return np.array([np.cos(pitch) * np.sin(yaw), np.sin(pitch),
                     np.cos(pitch) * np.cos(yaw)], dtype=np.float32)
