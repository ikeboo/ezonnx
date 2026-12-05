from typing import Tuple

import cv2
import numpy as np
from ezonnx.core.inferencer import Inferencer
from ..data_classes.object_detection import ObjectDetectionResult
from ..ops.preprocess import image_from_path, resize_with_aspect_ratio
from ..ops.postprocess import nms


class RTMDet(Inferencer):
    """RTMDet ONNX model for object detection.

    Args:
        identifier (str): Model identifier, e.g., "n-person","m-person","n-hand",
                                    "tiny-coco","s-coco",
                                    "m-coco","l-coco","x-coco".
        conf_thresh (float): Confidence threshold for filtering detections. Default is 0.3.
        size (int): Input image size for the model. Default is 640. must be a multiple of 16.
        iou_thresh (float): IoU conf_thresh for Non-Maximum Suppression (NMS). Default is 0.45.
        onnx_path (Optional[str]): Path to a local ONNX model file. If provided, the model will be loaded from this path instead of downloading. Default is None.

    Examples:
        Usage example:
        ::
            from ezonnx import RTMDet

            rtm = RTMDet("s-coco")  # you can choose "n-person","m-person","n-hand",
                                    "tiny-coco","s-coco",
                                    "m-coco","l-coco","x-coco"
            result = rtm("image.jpg")

            print(result.boxes)  # (N, 4) array of bounding boxes
            print(result.labels)  # (N,) array of class labels
            print(result.scores)  # (N,) array of confidence scores
            print(result.visualized_img)  # (H, W, 3) image with

    """

    def __init__(
        self,
        identifier: str | None = None,
        *,
        onnx_path: str | None = None,
        conf_thresh: float = 0.3,
        iou_thresh: float = 0.45,
        size: int = 640,
        device: str = "cpu",
        cuda: bool | None = None,
    ) -> None:
        if onnx_path is None:
            identifier = "s-coco" if identifier is None else identifier
            self._check_identifier(
                identifier,
                [
                    "n-person",
                    "m-person",
                    "n-hand",
                    "tiny-coco",
                    "s-coco",
                    "m-coco",
                    "l-coco",
                    "x-coco",
                ],
            )
            # Initialize model
            repo_id = "bukuroo/RTMDet-ONNX"
            filename = f"rtmdet_{identifier}.onnx"
            self.sess = self._download_and_compile(repo_id, filename, device=device, cuda=cuda)
        else:
            self.sess = self._compile_from_path(onnx_path, device=device, cuda=cuda)
        self.input_name = self.sess.get_inputs()[0].name
        self.size = size
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh

    def __call__(self, input: str | np.ndarray) -> ObjectDetectionResult:
        """Run inference on the input image.

        Args:
            image (Union[str, np.ndarray]): Input image path or image array.

        Returns:
            ObjectDetectionResult: Inference result containing boxes and classes.
        """
        image = image_from_path(input)
        input_tensor, ratio = self._preprocess(image)
        outputs = self.sess.run(None, {self.input_name: input_tensor})
        return self._postprocess(outputs, original_img=image, ratio=ratio)

    def _preprocess(self, input: str | np.ndarray) -> Tuple[np.ndarray, float]:
        """Preprocess the input image for the model.

        Args:
            image (np.ndarray): Input image array.

        Returns:
            np.ndarray: Preprocessed image tensor in shape (1, 3, H, W).
        """
        image = image_from_path(input)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        padded_image, ratio = resize_with_aspect_ratio(image, self.size)
        # normalize image, rtmdet uses 0-255 range with mean/std
        mean = np.array([123.675, 116.28, 103.53])
        std = np.array([58.395, 57.12, 57.375])
        tensor = (padded_image - mean) / std
        tensor = np.transpose(tensor, [2, 0, 1])
        return tensor[None, :].astype("float32"), ratio

    def _postprocess(
        self,
        output: list[np.ndarray],
        *,
        original_img: np.ndarray,
        ratio: float,
    ) -> ObjectDetectionResult:
        boxes = output[0][0][:, :4]  # unit is pixel in resized image
        scores = output[0][0][:, 4]
        classes = output[1][0]

        # filter by score conf_thresh
        boxes = boxes[scores >= self.conf_thresh]
        classes = classes[scores >= self.conf_thresh]
        scores = scores[scores >= self.conf_thresh]

        # nms
        keep_id = nms(boxes, scores, iou_thr=self.iou_thresh)

        boxes = boxes[keep_id]
        classes = classes[keep_id]
        scores = scores[keep_id]

        # scale to original image
        boxes = np.array(boxes) / ratio

        return ObjectDetectionResult(
            original_img=original_img, boxes=boxes, labels=classes, scores=scores
        )
