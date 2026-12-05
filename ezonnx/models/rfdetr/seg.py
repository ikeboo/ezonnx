import cv2
import numpy as np

from ...data_classes.object_detection import InstanceSegmentationResult
from ...ops.preprocess import image_from_path
from .det import RFDETR


class RFDETRSeg(RFDETR):
    """RF-DETR instance segmentation."""

    repo_id = "bukuroo/RFDETRSeg-ONNX"
    model_slug = "rfdetrseg"
    identifiers = ("preview",)
    default_identifier = "preview"

    def __call__(self, input: str | np.ndarray) -> InstanceSegmentationResult:
        image = image_from_path(input)
        output = self.sess.run(None, {self.input_name: self._preprocess(image)})
        return self._postprocess(output, original_img=image)

    def _postprocess(
        self, output: list[np.ndarray], *, original_img: np.ndarray
    ) -> InstanceSegmentationResult:
        raw_boxes, logits, raw_masks = output
        boxes, labels, scores, keep = self._decode_detections(raw_boxes, logits, original_img.shape)
        if not len(keep):
            return InstanceSegmentationResult.empty(original_img)

        height, width = original_img.shape[:2]
        input_w, input_h = self.input_size
        scale = max(width / input_w, height / input_h)
        padded_size = (round(input_w * scale), round(input_h * scale))
        masks = np.stack(
            [
                cv2.resize(
                    mask.astype(np.float32, copy=False), padded_size, interpolation=cv2.INTER_LINEAR
                )[:height, :width]
                > 0
                for mask in raw_masks[0, keep]
            ]
        )
        return InstanceSegmentationResult(
            original_img=original_img, boxes=boxes, labels=labels, scores=scores, masks=masks
        )
