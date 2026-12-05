import cv2
import numpy as np

from ..core.inferencer import Inferencer
from ..data_classes.image_processing import ImageProcessingResult
from ..ops.preprocess import image_from_path, standard_preprocess


class LaMa(Inferencer):
    """Image inpainting inside a binary mask."""

    def __init__(
        self,
        identifier: str | None = None,
        *,
        onnx_path: str | None = None,
        device: str = "cpu",
        cuda: bool | None = None,
    ) -> None:
        if onnx_path is None:
            identifier = "default" if identifier is None else identifier
            self._check_identifier(identifier, ("default",))
            self.sess = self._download_and_compile(
                "bukuroo/LaMa-ONNX", f"lama_{identifier}.onnx", device=device, cuda=cuda
            )
        else:
            self.sess = self._compile_from_path(onnx_path, device=device, cuda=cuda)
        image_input, mask_input = self.sess.get_inputs()
        self.input_name = image_input.name
        self.mask_input_name = mask_input.name
        height, width = image_input.shape[-2:]
        self.input_size = (
            width if isinstance(width, int) else 512,
            height if isinstance(height, int) else 512,
        )

    def __call__(self, input: str | np.ndarray, *, mask: str | np.ndarray) -> ImageProcessingResult:
        image = image_from_path(input)
        mask_img = image_from_path(mask, gray_scale=True)
        if mask_img.ndim != 2 or mask_img.shape != image.shape[:2]:
            raise ValueError("mask must be single-channel and match the input image size.")
        tensor, mask_tensor = self._preprocess(image, mask=mask_img)
        output = self.sess.run(None, {self.input_name: tensor, self.mask_input_name: mask_tensor})
        return self._postprocess(output, original_img=image, mask=mask_img > 0)

    def _preprocess(
        self, input: str | np.ndarray, *, mask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        tensor = standard_preprocess(image_from_path(input), self.input_size, standardize=False)
        resized_mask = cv2.resize(
            (mask > 0).astype(np.uint8), self.input_size, interpolation=cv2.INTER_NEAREST
        )
        return tensor, resized_mask[None, None].astype(np.float32)

    def _postprocess(
        self, output: list[np.ndarray], *, original_img: np.ndarray, mask: np.ndarray
    ) -> ImageProcessingResult:
        rgb = np.clip(output[0][0].transpose(1, 2, 0), 0, 255).astype(np.uint8)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        return ImageProcessingResult(
            original_img=original_img,
            processed_img=cv2.resize(bgr, original_img.shape[1::-1]),
            mask=mask,
        )
