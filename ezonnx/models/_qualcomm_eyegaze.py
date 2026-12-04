"""Qualcomm EyeGaze FP32 asset and per-eye tensor/angle adapters."""
import hashlib
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

import cv2
import numpy as np

# Float ONNX release linked from https://huggingface.co/qualcomm/EyeGaze.
_RELEASE = "v0.68.0"
_URL = (
    "https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/"
    f"models/eyegaze/releases/{_RELEASE}/eyegaze-onnx-float.zip"
)
_SHA256 = "65b36518a4a7e6a67e3427b1ca28564f77cd2e3fc95b39776bdacb29ab2aeea0"
_MEMBERS = {"eyegaze.data": 9939456, "eyegaze.onnx": 1858847}
_MEMBER_DIR = "eyegaze-onnx-float/eyegaze_onnx/"


def get_qualcomm_eyegaze_weights() -> str:
    cache = Path.home() / ".cache" / "ezonnx" / "qualcomm-eyegaze" / _RELEASE
    model = cache / "eyegaze.onnx"

    def cached(filename: str, size: int) -> bool:
        try:
            return (cache / filename).stat().st_size == size
        except FileNotFoundError:
            return False

    if all(cached(filename, size) for filename, size in _MEMBERS.items()):
        return str(model)

    cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache) as directory:
        staging = Path(directory)
        archive = staging / "model.zip"
        with urlopen(_URL, timeout=60) as response, archive.open("wb") as dest:
            shutil.copyfileobj(response, dest)
        if hashlib.sha256(archive.read_bytes()).hexdigest() != _SHA256:
            raise ValueError("Qualcomm EyeGaze download failed its SHA-256 check.")
        with ZipFile(archive) as bundle:
            for filename in _MEMBERS:
                with bundle.open(_MEMBER_DIR + filename) as src:
                    with (staging / filename).open("wb") as dest:
                        shutil.copyfileobj(src, dest)
        # Keep the ONNX external data filename and publish the graph last.
        for filename in _MEMBERS:
            (staging / filename).replace(cache / filename)
    return str(model)


def preprocess_eye(image: np.ndarray, *, right_eye: bool) -> np.ndarray:
    # The landmarks pipeline supplies a roll-aligned square. Take a centered
    # 5:3 region without distorting the eye to the network's aspect ratio.
    height = max(1, round(image.shape[1] * 96 / 160))
    start = (image.shape[0] - height) // 2
    gray = cv2.cvtColor(image[start:start + height], cv2.COLOR_BGR2GRAY)
    interpolation = cv2.INTER_AREA if image.shape[1] > 160 else cv2.INTER_LINEAR
    gray = cv2.resize(gray, (160, 96), interpolation=interpolation)
    gray = cv2.equalizeHist(gray)
    if right_eye:
        gray = gray[:, ::-1]
    return gray[None].astype(np.float32, order="C") / 255.0


def eye_vector(output: np.ndarray, *, right_eye: bool) -> np.ndarray:
    # The upstream app mirrors the anatomical right eye before inference;
    # undo that yaw flip, then convert from image axes to right/up/toward.
    pitch, yaw = np.asarray(output).reshape(2)
    if right_eye:
        yaw = -yaw
    return np.array([-np.cos(pitch) * np.sin(yaw), -np.sin(pitch),
                     np.cos(pitch) * np.cos(yaw)], dtype=np.float32)
