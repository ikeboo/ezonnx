import numpy as np

from ..core.inferencer import Inferencer
from ..data_classes.depth import DepthResult
from ..ops.preprocess import image_from_path, standard_preprocess


class DepthAnythingV2(Inferencer):
    """Depth Anything V2 ONNX model for relative monocular depth estimation.

    Args:
        backbone: Model variant: "small", "base", or "large".
        quantize: Optional ONNX variant: "q4", "quantized", or "fp16".
        size: Square model input size in pixels (default: 518).
        onnx_path: Local model path. If omitted, download the selected variant.
    """

    def __init__(
        self,
        backbone: str,
        quantize: str | None = None,
        size: int = 518,
        onnx_path: str | None = None,
    ) -> None:
        if onnx_path is None:
            self._check_backbone(backbone, ["small", "base", "large"])
            self._check_quantize(quantize, [None, "q4", "quantized", "fp16"])

            if quantize is None:
                self.sess = self._download_and_compile(
                    "bukuroo/DepthAnythingV2-ONNX", f"depthanythingv2_{backbone}.onnx"
                )
            else:
                repo_id = f"onnx-community/depth-anything-v2-{backbone}"
                self.sess = self._download_and_compile(repo_id, "onnx/model.onnx", quantize)
        else:
            self.sess = self._compile_from_path(onnx_path)
        self.input_name = self.sess.get_inputs()[0].name
        self.size = size

    def __call__(self, image: str | np.ndarray) -> DepthResult:
        """Estimate relative inverse depth from a file path or OpenCV BGR image."""
        image = image_from_path(image)
        tensor = self._preprocess(image)
        outputs = self.sess.run(None, {self.input_name: tensor})
        return self._postprocess(outputs[0], image)

    def _preprocess(self, image: np.ndarray) -> np.ndarray:
        return standard_preprocess(image, (self.size, self.size))

    def _postprocess(self, output: np.ndarray, image: np.ndarray) -> DepthResult:
        return DepthResult.from_prediction(image, output)
