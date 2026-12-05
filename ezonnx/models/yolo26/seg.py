import numpy as np

from ...data_classes.object_detection import InstanceSegmentationResult
from ...ops.postprocess import decode_instance_masks
from ..yolo.det import _YOLO


class YOLO26Seg(_YOLO[InstanceSegmentationResult]):
    """Segment objects with an end-to-end YOLO26-seg ONNX export."""

    default_conf_thresh = 0.3

    def _postprocess(
        self, output: list[np.ndarray], *, original_img: np.ndarray, ratio: float
    ) -> InstanceSegmentationResult:
        detections = output[0][0]
        detections = detections[detections[:, 4] >= self.conf_thresh]
        if not len(detections):
            return InstanceSegmentationResult.empty(original_img)
        prototypes = output[1][0]
        boxes = detections[:, :4] / ratio
        masks = decode_instance_masks(
            boxes,
            detections[:, 6 : 6 + len(prototypes)],
            prototypes,
            input_size=self.input_size,
            image_shape=original_img.shape,
            ratio=ratio,
        )
        return InstanceSegmentationResult(
            original_img=original_img,
            boxes=boxes,
            labels=detections[:, 5].astype(np.int64),
            scores=detections[:, 4],
            masks=masks,
        )
