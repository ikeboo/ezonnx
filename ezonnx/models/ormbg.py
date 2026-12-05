import cv2
import numpy as np
from typing import Optional
from ..core.inferencer import Inferencer
from ..data_classes.image_processing import ImageProcessingResult
from ..ops.preprocess import standard_preprocess, image_from_path, resize_with_aspect_ratio


class ORMBG(Inferencer):
    """ORMBG ONNX model for person-background removal.

    Args:
        quantize (Optional[str]): Quantization type, e.g., "q4", "quantized". Default is None.
        onnx_path (Optional[str]): Path to the ONNX model file. If None, the model will be downloaded. Default is None.

    Examples:
        ::

            from ezonnx import ORMBG
            model = ORMBG()
            result = model("image.jpg")
            print(result.processed_img)  # bg removed image (H, W, 3)
            print(result.mask)  # mask (H, W)  0 to 1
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
            self._check_quantize(quantize, [None, "q4", "quantized", "fp16"])

            if quantize is None:
                self.sess = self._download_and_compile(
                    "bukuroo/ORMBG-ONNX", "ormbg_default.onnx", device=device, cuda=cuda
                )
            else:
                self.sess = self._download_and_compile(
                    "onnx-community/ormbg-ONNX",
                    "onnx/model.onnx",
                    quantize,
                    device=device,
                    cuda=cuda,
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
            ImageProcessingResult: Foreground image and its opacity mask.
        """
        image = image_from_path(input)
        tensor, ratio = self._preprocess(image)
        outputs = self.sess.run(None, {self.input_name: tensor})
        return self._postprocess(outputs, original_img=image, ratio=ratio)

    def _preprocess(self, input: str | np.ndarray) -> tuple[np.ndarray, float]:
        """Preprocess the input image for the model.

        Args:
            image (np.ndarray): Input image array.

        Returns:
            np.ndarray: Preprocessed image tensor in shape (1, 3, H, W).
        """
        image, ratio = resize_with_aspect_ratio(image_from_path(input), self.size)

        return standard_preprocess(image, standardize=False), ratio

    def _postprocess(
        self,
        output: list[np.ndarray],
        *,
        original_img: np.ndarray,
        ratio: float,
    ) -> ImageProcessingResult:
        mask = output[0][0][0]
        mask = mask[
            : max(1, int(original_img.shape[0] * ratio)),
            : max(1, int(original_img.shape[1] * ratio)),
        ]
        mask = cv2.resize(
            mask, (original_img.shape[1], original_img.shape[0]), interpolation=cv2.INTER_LINEAR
        )
        processed_image = (original_img * mask[..., None]).astype(np.uint8)
        return ImageProcessingResult(
            original_img=original_img, processed_img=processed_image, mask=mask
        )
