import cv2
import numpy as np

from ..core.downloader import get_weights
from ..core.inferencer import Inferencer
from ..data_classes.object_detection import FaceDetectionResult
from ..ops.postprocess import xlylwh2xyxy
from ..ops.preprocess import image_from_path, letterbox


class YuNet(Inferencer):
    """Face detection and landmark estimation using OpenCV's YuNet backend."""

    def __init__(
        self,
        identifier: str | None = None,
        *,
        onnx_path: str | None = None,
        quantize: str | None = None,
        size: int = 640,
        conf_thresh: float = 0.3,
        iou_thresh: float = 0.3,
        top_k: int = 500,
    ) -> None:
        if onnx_path is None:
            identifier = "default" if identifier is None else identifier
            self._check_identifier(identifier, ("default",))
            self._check_quantize(quantize, (None, "int8"))
            suffix = f"_{quantize}" if quantize is not None else ""
            onnx_path = get_weights("bukuroo/YuNet-ONNX", f"yunet_{identifier}{suffix}.onnx")
        self._model = cv2.FaceDetectorYN.create(
            str(onnx_path),
            "",
            (size, size),
            score_threshold=conf_thresh,
            top_k=top_k,
            nms_threshold=iou_thresh,
        )
        self.size = size

    def __call__(self, input: str | np.ndarray) -> FaceDetectionResult:
        image = image_from_path(input)
        padded, ratio = self._preprocess(image)
        _, output = self._model.detect(padded)
        return self._postprocess(output, original_img=image, ratio=ratio)

    def _preprocess(self, input: str | np.ndarray) -> tuple[np.ndarray, float]:
        return letterbox(image_from_path(input), self.size)

    def _postprocess(
        self, output: np.ndarray | None, *, original_img: np.ndarray, ratio: float
    ) -> FaceDetectionResult:
        faces = np.empty((0, 15), np.float32) if output is None else np.asarray(output, np.float32)
        return FaceDetectionResult(
            original_img=original_img,
            boxes=xlylwh2xyxy(faces[:, :4]) / ratio,
            scores=faces[:, 14],
            keypoints=faces[:, 4:14].reshape(-1, 5, 2) / ratio,
            keypoint_thresh=0,
        )
