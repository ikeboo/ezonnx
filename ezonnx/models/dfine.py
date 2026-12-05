from typing import Tuple

import cv2
import numpy as np
from scipy.special import softmax

from ezonnx.core.inferencer import Inferencer
from ..data_classes.object_detection import ObjectDetectionResult
from ..ops.preprocess import image_from_path, resize_with_aspect_ratio


class DFINE(Inferencer):
    """D-FINE ONNX model for object detection.

    Args:
        identifier (str): Model identifier, e.g., "s", "m", "l", "x".
        quantize (Optional[str]): Quantization type, e.g., "q4", "quantized", "fp16". Default is None.
        conf_thresh (float): Confidence threshold for filtering detections. Default is 0.3.
        size (int): Input image size for the model. Default is 640. must be a multiple of 32.
    """

    def __init__(
        self,
        identifier: str | None = None,
        *,
        onnx_path: str | None = None,
        quantize: str | None = None,
        conf_thresh: float = 0.3,
        size: int = 640,
        device: str = "cpu",
        cuda: bool | None = None,
    ) -> None:
        if onnx_path is None:
            identifier = "s" if identifier is None else identifier
            self._check_identifier(identifier, ["s", "m", "l", "x"])
            self._check_quantize(quantize, [None, "q4", "quantized", "fp16"])
            # Initialize model
            if quantize is None:
                self.sess = self._download_and_compile(
                    "bukuroo/DFINE-ONNX", f"dfine_{identifier}.onnx", device=device, cuda=cuda
                )
            else:
                repo_id = f"onnx-community/dfine_{identifier}_obj365-ONNX"
                self.sess = self._download_and_compile(
                    repo_id, "onnx/model.onnx", quantize, device=device, cuda=cuda
                )
        else:
            self.sess = self._compile_from_path(onnx_path, device=device, cuda=cuda)
        self.input_name = self.sess.get_inputs()[0].name
        self.size = size
        self.conf_thresh = conf_thresh

    def __call__(self, input: str | np.ndarray) -> ObjectDetectionResult:
        """Run inference on the input image.

        Args:
            image (Union[str, np.ndarray]): Input image path or image array.

        Returns:
            ObjectDetectionResult: Inference result containing boxes and classes.
        """
        image = image_from_path(input)
        input_tensor, ratio = self._preprocess(image)
        output = self.sess.run(None, {self.input_name: input_tensor})
        return self._postprocess(output, original_img=image, ratio=ratio)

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
        tensor = padded_image / 255.0
        tensor = np.transpose(tensor, [2, 0, 1])
        return tensor[None, :].astype("float32"), ratio

    def _postprocess(
        self,
        output: list[np.ndarray],
        *,
        original_img: np.ndarray,
        ratio: float,
    ) -> ObjectDetectionResult:
        logits, boxes = output
        logits = logits[0]  # Remove batch dimension

        boxes = boxes[0].copy()
        # convert xcycwh to xyxy
        boxes[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
        boxes[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
        boxes[:, 2] = boxes[:, 0] + boxes[:, 2]
        boxes[:, 3] = boxes[:, 1] + boxes[:, 3]
        # scale boxes back to original image size
        boxes = boxes * self.size / ratio

        # Calculate scores using softmax
        scores = softmax(logits, axis=1)
        # Get the best class and its score for each box
        classes = np.argmax(scores, axis=1)
        scores = np.max(scores, axis=1)

        # Filter out low-confidence detections
        mask = scores >= self.conf_thresh
        boxes = boxes[mask]
        classes = classes[mask]
        scores = scores[mask]

        return ObjectDetectionResult(
            original_img=original_img, boxes=boxes, labels=classes, scores=scores
        )
