import cv2
import numpy as np
from typing import Optional
from ezonnx.core.inferencer import Inferencer
from ..data_classes.image_processing import ImageProcessingResult
from ..ops.preprocess import standard_preprocess, image_from_path


class RMBG14(Inferencer):
    """RMBG1.4 ONNX model for background removal.

    Args:
        quantize (Optional[str]): Quantization type, e.g., "quantized","fp16". Default is None.
        size (int): Input image size for the model. Default is 1024.

    Examples:
        ::

            from ezonnx import RMBG14
            rmbg = RMBG14(size=1024)
            result = rmbg("image.jpg")
            print(result.original_img)  # (H, W, 3)
            print(result.processed_img)  # (H, W, 3)
    """

    def __init__(
        self,
        identifier: str | None = None,
        *,
        onnx_path: str | None = None,
        quantize: Optional[str] = None,
        size: int = 1024,
        device: str = "cpu",
        cuda: bool | None = None,
    ) -> None:
        if onnx_path is None:
            identifier = "default" if identifier is None else identifier
            self._check_identifier(identifier, ("default",))
            self._check_quantize(quantize, [None, "quantized", "fp16"])

            repo_id = "briaai/RMBG-1.4"
            filename = "onnx/model.onnx"
            self.sess = self._download_and_compile(
                repo_id, filename, quantize, device=device, cuda=cuda
            )
        else:
            self.sess = self._compile_from_path(onnx_path, device=device, cuda=cuda)
        self.input_name = self.sess.get_inputs()[0].name
        self.size = size

    def __call__(self, input: str | np.ndarray) -> ImageProcessingResult:
        """Run inference on the input image.

        Args:
            image (Union[str, np.ndarray]): Input image path or image array.

        Returns:
            ImageProcessingResult: Inference result containing original and processed images.
        """
        image = image_from_path(input)

        tensor = self._preprocess(image)
        outputs = self.sess.run(None, {self.input_name: tensor})
        return self._postprocess(outputs, original_img=image)

    def _preprocess(self, input: str | np.ndarray) -> np.ndarray:
        """Preprocess the input image for the model.

        Args:
            image (np.ndarray): Input image array.

        Returns:
            np.ndarray: Preprocessed image tensor in shape (1, 3, H, W).
        """
        image = image_from_path(input)

        return standard_preprocess(
            image, (self.size, self.size), std=(1, 1, 1), mean=(0.5, 0.5, 0.5)
        )

    def _postprocess(
        self,
        output: list[np.ndarray],
        *,
        original_img: np.ndarray,
    ) -> ImageProcessingResult:
        mask = output[0][0][0]
        mask = cv2.resize(
            mask, (original_img.shape[1], original_img.shape[0]), interpolation=cv2.INTER_LINEAR
        )
        processed_image = (original_img * mask[..., None]).astype(np.uint8)

        return ImageProcessingResult(
            original_img=original_img, mask=mask, processed_img=processed_image
        )
