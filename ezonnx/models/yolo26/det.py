import numpy as np

from ...data_classes.object_detection import ObjectDetectionResult
from ..yolo.det import _YOLO


class YOLO26(_YOLO[ObjectDetectionResult]):
    """Detect objects with an end-to-end YOLO26 ONNX export."""

    def _postprocess(
        self, output: list[np.ndarray], *, original_img: np.ndarray, ratio: float
    ) -> ObjectDetectionResult:
        detections = output[0][0]
        detections = detections[detections[:, 4] >= self.conf_thresh]
        return ObjectDetectionResult(
            original_img=original_img,
            boxes=detections[:, :4] / ratio,
            scores=detections[:, 4],
            labels=detections[:, 5].astype(np.int64),
        )
