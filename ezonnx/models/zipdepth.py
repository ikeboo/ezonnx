import numpy as np

from ..core.inferencer import Inferencer
from ..data_classes.depth import DepthResult
from ..ops.preprocess import image_from_path, standard_preprocess

_HF_REPO = "bukuroo/ZipDepth-ONNX"
_HF_FILENAME = "zipdepth_default.onnx"
_STRIDE = 32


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
        device: str = "cpu",
        cuda: bool | None = None,
    ) -> None:
        if not isinstance(size, int) or size < _STRIDE or size % _STRIDE:
            raise ValueError("size must be a positive integer multiple of 32.")
        self.size = size
        if onnx_path is None:
            identifier = "default" if identifier is None else identifier
            self._check_identifier(identifier, ("default",))
            self.sess = self._download_and_compile(_HF_REPO, _HF_FILENAME, device=device, cuda=cuda)
        else:
            self.sess = self._compile_from_path(onnx_path, device=device, cuda=cuda)
        self.input_name = self.sess.get_inputs()[0].name

    def __call__(self, input: str | np.ndarray) -> DepthResult:
        """Run inference on a file path or an OpenCV BGR image."""
        image = image_from_path(input)
        tensor = self._preprocess(image)
        (output,) = self.sess.run(["predicted_depth"], {self.input_name: tensor})
        return self._postprocess(output, original_img=image)

    def _preprocess(self, input: str | np.ndarray) -> np.ndarray:
        image = image_from_path(input)
        if image.ndim != 3 or image.shape[2] != 3 or not image.size:
            raise ValueError("Expected a non-empty BGR image with shape (H, W, 3).")
        height, width = image.shape[:2]
        scale = self.size / max(height, width)
        input_width = max(_STRIDE, round(width * scale / _STRIDE) * _STRIDE)
        input_height = max(_STRIDE, round(height * scale / _STRIDE) * _STRIDE)
        # The ONNX graph already applies ImageNet mean/std. OpenCV size is (W, H).
        tensor = standard_preprocess(image, (input_width, input_height), standardize=False)
        return np.ascontiguousarray(tensor)

    def _postprocess(self, output: np.ndarray, *, original_img: np.ndarray) -> DepthResult:
        return DepthResult.from_prediction(original_img, output)
