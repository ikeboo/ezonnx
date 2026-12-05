import numpy as np

from ...core.inferencer import Inferencer
from ...data_classes.object_detection import ObjectDetectionResult
from ...ops.postprocess import sigmoid, xywh2xyxy
from ...ops.preprocess import image_from_path, resize_with_aspect_ratio, standard_preprocess


class RFDETR(Inferencer):
    """RF-DETR object detection."""

    repo_id = "bukuroo/RFDETR-ONNX"
    model_slug = "rfdetr"
    identifiers = ("n", "s", "m")
    default_identifier = "s"

    def __init__(
        self,
        identifier: str | None = None,
        *,
        onnx_path: str | None = None,
        conf_thresh: float = 0.3,
        device: str = "cpu",
        cuda: bool | None = None,
    ) -> None:
        if onnx_path is None:
            identifier = self.default_identifier if identifier is None else identifier
            self._check_identifier(identifier, self.identifiers)
            self.sess = self._download_and_compile(
                self.repo_id, f"{self.model_slug}_{identifier}.onnx", device=device, cuda=cuda
            )
        else:
            self.sess = self._compile_from_path(onnx_path, device=device, cuda=cuda)
        model_input = self.sess.get_inputs()[0]
        self.input_name = model_input.name
        height, width = model_input.shape[2:]
        self.input_size = (width, height)
        self.conf_thresh = conf_thresh

    def __call__(self, input: str | np.ndarray) -> ObjectDetectionResult:
        image = image_from_path(input)
        output = self.sess.run(None, {self.input_name: self._preprocess(image)})
        return self._postprocess(output, original_img=image)

    def _preprocess(self, input: str | np.ndarray) -> np.ndarray:
        image, _ = resize_with_aspect_ratio(image_from_path(input), self.input_size)
        return standard_preprocess(image)

    def _decode_detections(
        self, boxes: np.ndarray, logits: np.ndarray, image_shape: tuple[int, ...]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        probabilities = sigmoid(logits[0])
        labels = np.argmax(probabilities, axis=1)
        scores = np.max(probabilities, axis=1)
        keep = np.flatnonzero(scores >= self.conf_thresh)
        keep = keep[np.argsort(-scores[keep], kind="stable")]
        height, width = image_shape[:2]
        input_w, input_h = self.input_size
        ratio = min(input_w / width, input_h / height)
        scale = np.array([input_w, input_h, input_w, input_h], dtype=np.float32) / ratio
        boxes = xywh2xyxy(boxes[0, keep]) * scale
        return boxes, labels[keep], scores[keep], keep

    def _postprocess(
        self, output: list[np.ndarray], *, original_img: np.ndarray
    ) -> ObjectDetectionResult:
        boxes, labels, scores, _ = self._decode_detections(*output, original_img.shape)
        return ObjectDetectionResult(
            original_img=original_img, boxes=boxes, labels=labels, scores=scores
        )
