from abc import abstractmethod
from typing import Generic, TypeVar

import numpy as np

from ...core.inferencer import Inferencer
from ...data_classes.object_detection import ObjectDetectionResult
from ...ops.postprocess import nms, xywh2xyxy
from ...ops.preprocess import image_from_path, resize_with_aspect_ratio, standard_preprocess


DetectionResultT = TypeVar("DetectionResultT", bound=ObjectDetectionResult)


class _YOLO(Inferencer, Generic[DetectionResultT]):
    default_conf_thresh = 0.25

    def __init__(
        self,
        *,
        onnx_path: str,
        size: int | tuple[int, int] | None = None,
        conf_thresh: float | None = None,
        device: str = "cpu",
        cuda: bool | None = None,
    ) -> None:
        self.sess = self._compile_from_path(onnx_path, device=device, cuda=cuda)
        model_input = self.sess.get_inputs()[0]
        self.input_name = model_input.name
        if size is None:
            height, width = model_input.shape[2:]
            if not isinstance(height, int) or not isinstance(width, int):
                raise ValueError("Specify size for an ONNX model with dynamic input dimensions.")
            self.input_size = (width, height)
        else:
            self.input_size = (size, size) if isinstance(size, int) else size
        self.conf_thresh = self.default_conf_thresh if conf_thresh is None else conf_thresh

    def __call__(self, input: str | np.ndarray) -> DetectionResultT:
        image = image_from_path(input)
        tensor, ratio = self._preprocess(image)
        output = self.sess.run(None, {self.input_name: tensor})
        return self._postprocess(output, original_img=image, ratio=ratio)

    def _preprocess(self, input: str | np.ndarray) -> tuple[np.ndarray, float]:
        image, ratio = resize_with_aspect_ratio(image_from_path(input), self.input_size)
        return standard_preprocess(image, standardize=False), ratio

    @abstractmethod
    def _postprocess(
        self, output: list[np.ndarray], *, original_img: np.ndarray, ratio: float
    ) -> DetectionResultT:
        """Decode the export's output in source-image coordinates."""


class _YOLOWithNMS(_YOLO[DetectionResultT]):
    def __init__(
        self,
        *,
        onnx_path: str,
        size: int | tuple[int, int] | None = None,
        conf_thresh: float | None = None,
        iou_thresh: float = 0.45,
        device: str = "cpu",
        cuda: bool | None = None,
    ) -> None:
        super().__init__(
            onnx_path=onnx_path, size=size, conf_thresh=conf_thresh, device=device, cuda=cuda
        )
        self.iou_thresh = iou_thresh


class YOLO(_YOLOWithNMS[ObjectDetectionResult]):
    """Detect objects with a local YOLOv8 or YOLO11 ONNX export."""

    def _postprocess(
        self, output: list[np.ndarray], *, original_img: np.ndarray, ratio: float
    ) -> ObjectDetectionResult:
        predictions = output[0][0].T
        probabilities = predictions[:, 4:]
        scores = probabilities.max(axis=1)
        labels = probabilities.argmax(axis=1)
        keep = scores >= self.conf_thresh
        boxes = xywh2xyxy(predictions[keep, :4] / ratio)
        scores, labels = scores[keep], labels[keep]
        keep = nms(boxes, scores, self.iou_thresh)
        return ObjectDetectionResult(
            original_img=original_img, boxes=boxes[keep], scores=scores[keep], labels=labels[keep]
        )
