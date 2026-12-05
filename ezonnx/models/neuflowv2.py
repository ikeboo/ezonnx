import cv2
import numpy as np

from ..core.inferencer import Inferencer
from ..data_classes.optical_flow import OpticalFlowResult
from ..ops.preprocess import image_from_path, standard_preprocess


class NeuFlowV2(Inferencer):
    """Estimate optical flow from an image to a target image."""

    def __init__(
        self,
        identifier: str | None = None,
        *,
        onnx_path: str | None = None,
        device: str = "cpu",
        cuda: bool | None = None,
    ) -> None:
        if onnx_path is None:
            identifier = "mixed" if identifier is None else identifier
            self._check_identifier(identifier, ("mixed", "sintel", "things"))
            self.sess = self._download_and_compile(
                "bukuroo/NeuFlowV2-ONNX", f"neuflowv2_{identifier}.onnx", device=device, cuda=cuda
            )
        else:
            self.sess = self._compile_from_path(onnx_path, device=device, cuda=cuda)

        inputs = self.sess.get_inputs()
        self.input_names = [value.name for value in inputs]
        height, width = inputs[0].shape[2:]
        self.input_size = (width, height)

    def __call__(self, input: str | np.ndarray, *, target: str | np.ndarray) -> OpticalFlowResult:
        image = image_from_path(input)
        target_img = image_from_path(target)
        if image.shape[:2] != target_img.shape[:2]:
            raise ValueError("The input and target images must have the same dimensions.")
        tensors = self._preprocess(image, target=target_img)
        (output,) = self.sess.run(None, dict(zip(self.input_names, tensors)))
        return self._postprocess(output, original_img=image, target_img=target_img)

    def _preprocess(
        self, input: str | np.ndarray, *, target: str | np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        return (
            standard_preprocess(image_from_path(input), self.input_size, standardize=False),
            standard_preprocess(image_from_path(target), self.input_size, standardize=False),
        )

    def _postprocess(
        self, output: np.ndarray, *, original_img: np.ndarray, target_img: np.ndarray
    ) -> OpticalFlowResult:
        height, width = original_img.shape[:2]
        flow = output[0].transpose(1, 2, 0)
        flow_h, flow_w = flow.shape[:2]
        flow = cv2.resize(flow, (width, height))
        flow *= np.array([width / flow_w, height / flow_h], dtype=flow.dtype)
        return OpticalFlowResult(original_img=original_img, target_img=target_img, flow=flow)
