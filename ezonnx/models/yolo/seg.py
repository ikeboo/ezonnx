import numpy as np

from ...data_classes.object_detection import InstanceSegmentationResult
from ...ops.postprocess import decode_instance_masks, nms, xywh2xyxy
from .det import _YOLOWithNMS


class YOLOSeg(_YOLOWithNMS[InstanceSegmentationResult]):
    """Segment objects with a local YOLOv8-seg or YOLO11-seg ONNX export."""

    default_conf_thresh = 0.3

    def _postprocess(
        self, output: list[np.ndarray], *, original_img: np.ndarray, ratio: float
    ) -> InstanceSegmentationResult:
        predictions = output[0][0].T
        prototypes = output[1][0]
        mask_count = prototypes.shape[0]
        probabilities = predictions[:, 4:-mask_count]
        scores = probabilities.max(axis=1)
        labels = probabilities.argmax(axis=1)
        keep = scores >= self.conf_thresh
        if not np.any(keep):
            return InstanceSegmentationResult.empty(original_img)
        boxes = xywh2xyxy(predictions[keep, :4] / ratio)
        scores, labels = scores[keep], labels[keep]
        selected = nms(boxes, scores, self.iou_thresh)
        boxes = boxes[selected]
        masks = decode_instance_masks(
            boxes,
            predictions[keep, -mask_count:][selected],
            prototypes,
            input_size=self.input_size,
            image_shape=original_img.shape,
            ratio=ratio,
        )
        return InstanceSegmentationResult(
            original_img=original_img,
            boxes=boxes,
            labels=labels[selected],
            scores=scores[selected],
            masks=masks,
        )
