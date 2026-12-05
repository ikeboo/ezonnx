import numpy as np

from ..core.inferencer import Inferencer
from ..data_classes.depth import DepthResult
from ..ops.preprocess import image_from_path, standard_preprocess


class DepthAnythingV2(Inferencer):
    """Depth Anything V2 ONNX model for relative monocular depth estimation.

    Args:
        identifier: Model variant: "small", "base", or "large".
        quantize: Optional ONNX variant: "q4", "quantized", or "fp16".
        size: Square model input size in pixels (default: 518).
        onnx_path: Local model path. If omitted, download the selected variant.
    """

    def __init__(
        self,
        identifier: str | None = None,
        *,
        onnx_path: str | None = None,
        quantize: str | None = None,
        size: int = 518,
        device: str = "cpu",
        cuda: bool | None = None,
    ) -> None:
        if onnx_path is None:
            identifier = "small" if identifier is None else identifier
            self._check_identifier(identifier, ["small", "base", "large"])
            self._check_quantize(quantize, [None, "q4", "quantized", "fp16"])

            if quantize is None:
                self.sess = self._download_and_compile(
                    "bukuroo/DepthAnythingV2-ONNX",
                    f"depthanythingv2_{identifier}.onnx",
                    device=device,
                    cuda=cuda,
                )
            else:
                repo_id = f"onnx-community/depth-anything-v2-{identifier}"
                self.sess = self._download_and_compile(
                    repo_id, "onnx/model.onnx", quantize, device=device, cuda=cuda
                )
        else:
            self.sess = self._compile_from_path(onnx_path, device=device, cuda=cuda)
        self.input_name = self.sess.get_inputs()[0].name
        self.size = size

    def __call__(self, input: str | np.ndarray) -> DepthResult:
        """Estimate relative inverse depth from a file path or OpenCV BGR image."""
        image = image_from_path(input)
        tensor = self._preprocess(image)
        outputs = self.sess.run(None, {self.input_name: tensor})
        return self._postprocess(outputs[0], original_img=image)

    def _preprocess(self, input: str | np.ndarray) -> np.ndarray:
        image = image_from_path(input)
        return standard_preprocess(image, (self.size, self.size))

    def _postprocess(self, output: np.ndarray, *, original_img: np.ndarray) -> DepthResult:
        return DepthResult.from_prediction(original_img, output)
