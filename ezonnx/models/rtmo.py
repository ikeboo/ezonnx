from typing import Tuple

import numpy as np
from ezonnx.core.inferencer import Inferencer
from ..data_classes.object_detection import PoseDetectionResult
from ..ops.preprocess import image_from_path, resize_with_aspect_ratio


class RTMO(Inferencer):
    """RTMO ONNX model for multi person detection and pose estimation.

    Args:
        identifier (str): Model identifier, e.g., "t","s","m","l"
        conf_thresh (float): Confidence threshold for filtering detections. Default is 0.3.
        size (int): Input image size for the model. Default is 640. must be a multiple of 16.
        iou_thresh (float): IoU conf_thresh for Non-Maximum Suppression (NMS). Default is 0.45.
        onnx_path (Optional[str]): Path to a local ONNX model file. If provided, the model will be loaded from this path instead of downloading. Default is None.

    Examples:
        Usage example:
        ::
            from ezonnx import RTMO

            rtmo = RTMO("s")  # you can choose "t","s","m","l"
            result = rtmo("image.jpg")

            print(result.boxes)  # (N, 4) array of bounding boxes
            print(result.keypoints)  # (N,17,2) array of keypoints for each box
            print(result.scores)  # (N,) array of confidence scores
            print(result.keypoint_scores)  # (N,17) array of keypoint confidence scores
            print(result.visualized_img)  # (H, W, 3) image with

    """

    def __init__(
        self,
        identifier: str | None = None,
        *,
        onnx_path: str | None = None,
        conf_thresh: float = 0.5,
        keypoint_thresh: float = 0.45,
        size: int = 640,
        device: str = "cpu",
        cuda: bool | None = None,
    ) -> None:
        if onnx_path is None:
            identifier = "s" if identifier is None else identifier
            self._check_identifier(identifier, ["t", "s", "m", "l"])
            # Initialize model
            repo_id = "bukuroo/RTMO-ONNX"
            filename = f"rtmo_{identifier}.onnx"
            self.sess = self._download_and_compile(repo_id, filename, device=device, cuda=cuda)
        else:
            self.sess = self._compile_from_path(onnx_path, device=device, cuda=cuda)
        self.input_name = self.sess.get_inputs()[0].name
        self.size = size
        self.conf_thresh = conf_thresh
        self.keypoint_thresh = keypoint_thresh

    def __call__(self, input: str | np.ndarray) -> PoseDetectionResult:
        """Run inference on the input image.

        Args:
            image (Union[str, np.ndarray]): Input image path or image array.

        Returns:
            PoseDetectionResult: Inference result containing boxes and keypoints.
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
        padded, ratio = resize_with_aspect_ratio(image_from_path(input), self.size)
        tensor = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32)
        return tensor, ratio

    def _postprocess(
        self,
        output: list[np.ndarray],
        *,
        original_img: np.ndarray,
        ratio: float,
    ) -> PoseDetectionResult:
        detections = output[0][0]
        keep = detections[:, 4] >= self.conf_thresh
        keypoints = output[1][0, keep]
        return PoseDetectionResult(
            original_img=original_img,
            boxes=detections[keep, :4] / ratio,
            scores=detections[keep, 4],
            keypoints=keypoints[..., :2] / ratio,
            keypoint_scores=keypoints[..., 2],
            keypoint_thresh=self.keypoint_thresh,
        )
