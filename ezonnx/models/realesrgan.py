import cv2
import numpy as np

from ..core.inferencer import Inferencer
from ..data_classes.image_processing import ImageProcessingResult
from ..ops.preprocess import image_from_path, standard_preprocess


class RealESRGAN(Inferencer):
    """Real-ESRGAN image super-resolution."""

    def __init__(
        self,
        identifier: str | None = None,
        *,
        onnx_path: str | None = None,
        size: int | None = None,
        device: str = "cpu",
        cuda: bool | None = None,
    ) -> None:
        if onnx_path is None:
            identifier = "x4plus-128" if identifier is None else identifier
            self._check_identifier(identifier, ("x4plus-128",))
            if size is not None:
                raise ValueError("Select the published input size through identifier (x4plus-128).")
            self.sess = self._download_and_compile(
                "bukuroo/RealESRGAN-ONNX", f"realesrgan_{identifier}.onnx", device=device, cuda=cuda
            )
        else:
            self.sess = self._compile_from_path(onnx_path, device=device, cuda=cuda)

        model_input = self.sess.get_inputs()[0]
        self.input_name = model_input.name
        height, width = model_input.shape[-2:]
        if size is not None:
            height = width = size
        if not isinstance(height, int) or not isinstance(width, int):
            raise ValueError("Specify size for an ONNX model with dynamic input dimensions.")
        self.input_size = (width, height)

    def __call__(self, input: str | np.ndarray) -> ImageProcessingResult:
        image = image_from_path(input)
        output = self.sess.run(None, {self.input_name: self._preprocess(image)})
        return self._postprocess(output, original_img=image)

    def _preprocess(self, input: str | np.ndarray) -> np.ndarray:
        return standard_preprocess(image_from_path(input), self.input_size, standardize=False)

    def _postprocess(
        self, output: list[np.ndarray], *, original_img: np.ndarray
    ) -> ImageProcessingResult:
        rgb = np.clip(output[0][0].transpose(1, 2, 0) * 255, 0, 255).astype(np.uint8)
        return ImageProcessingResult(
            original_img=original_img, processed_img=cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        )
