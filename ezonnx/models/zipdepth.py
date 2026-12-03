import cv2
import numpy as np

from ..core.inferencer import Inferencer
from ..data_classes.image_processing import ImageProcessingResult
from ..ops.preprocess import image_from_path, standard_preprocess

_HF_REPO = "Jens-Duttke/ZipDepth-ONNX"
_HF_FILENAME = "zipdepth_fp32_opset17.onnx"
_STRIDE = 32


class ZipDepthResult(ImageProcessingResult):
    """Depth result at the original image size.

    `inverse_depth` is the model's unnormalized relative inverse depth (larger
    means nearer), resized to the original image. It is not a metric distance.
    `map` is the per-image min-max normalized map in [0, 1], and
    `processed_img` is its uint8 grayscale visualization in BGR.
    """

    inverse_depth: np.ndarray
    map: np.ndarray


class ZipDepth(Inferencer):
    """FP32 ZipDepth monocular relative inverse-depth inference.

    Use `ZipDepth()` or `ZipDepth("default")` to download the published model,
    or `ZipDepth(onnx_path="model.onnx")` to use a local copy. `size` is the
    longest input side; the shorter side is rounded to a multiple of 32.
    """

    def __init__(
        self,
        identifier: str | None = None,
        *,
        onnx_path: str | None = None,
        size: int = 384,
        cuda: bool = True,
    ) -> None:
        if not isinstance(size, int) or size < _STRIDE or size % _STRIDE:
            raise ValueError("size must be a positive integer multiple of 32.")
        if identifier is not None:
            self._check_backbone(identifier, ["default"])

        self.size = size
        if onnx_path is None:
            self.sess = self._download_and_compile(_HF_REPO, _HF_FILENAME, cuda=cuda)
        else:
            self.sess = self._compile_from_path(onnx_path, cuda=cuda)
        self.input_name = self.sess.get_inputs()[0].name

    def __call__(self, image: str | np.ndarray) -> ZipDepthResult:
        """Run inference on a file path or an OpenCV BGR image."""
        image = image_from_path(image)
        tensor = self._preprocess(image)
        (output,) = self.sess.run(["predicted_depth"], {self.input_name: tensor})
        return self._postprocess(output, image)

    def _preprocess(self, image: np.ndarray) -> np.ndarray:
        if image.ndim != 3 or image.shape[2] != 3 or not image.size:
            raise ValueError("Expected a non-empty BGR image with shape (H, W, 3).")
        height, width = image.shape[:2]
        scale = self.size / max(height, width)
        input_width = max(_STRIDE, round(width * scale / _STRIDE) * _STRIDE)
        input_height = max(_STRIDE, round(height * scale / _STRIDE) * _STRIDE)
        # The ONNX graph already applies ImageNet mean/std. OpenCV size is (W, H).
        tensor = standard_preprocess(image, (input_width, input_height), standardize=False)
        return np.ascontiguousarray(tensor)

    def _postprocess(self, output: np.ndarray, image: np.ndarray) -> ZipDepthResult:
        height, width = image.shape[:2]
        inverse_depth = cv2.resize(output[0, 0], (width, height), interpolation=cv2.INTER_LINEAR)
        low, high = float(inverse_depth.min()), float(inverse_depth.max())
        if high > low:
            depth_map = (inverse_depth - low) / (high - low)
        else:
            depth_map = np.zeros_like(inverse_depth)
        gray = np.rint(depth_map * 255).astype(np.uint8)
        return ZipDepthResult(
            original_img=image,
            processed_img=cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR),
            map=depth_map,
            inverse_depth=inverse_depth,
        )
