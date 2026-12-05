import cv2
import numpy as np

from ..core.inferencer import Inferencer
from ..data_classes.image_matching import ImageMatchingResult
from ..data_classes.keypoint_detection import KeypointDetectionResult
from ..ops.preprocess import image_from_path, standard_preprocess
from .lightglue import LightGlue


class ALIKED(Inferencer):
    """Detect and describe local image features."""

    _identifiers = tuple(
        f"{variant}-{size}"
        for variant in ("16rot-top1k", "16rot-top2k", "32-top2k")
        for size in (640, 1280)
    )

    def __init__(
        self,
        identifier: str | None = None,
        *,
        onnx_path: str | None = None,
        device: str = "cpu",
        cuda: bool | None = None,
    ) -> None:
        if onnx_path is None:
            identifier = "16rot-top1k-640" if identifier is None else identifier
            self._check_identifier(identifier, self._identifiers)
            self.sess = self._download_and_compile(
                "bukuroo/ALIKED-ONNX", f"aliked_{identifier}.onnx", device=device, cuda=cuda
            )
        else:
            self.sess = self._compile_from_path(onnx_path, device=device, cuda=cuda)
        model_input = self.sess.get_inputs()[0]
        self.input_name = model_input.name
        self.height, self.width = model_input.shape[2:]

    def __call__(self, input: str | np.ndarray) -> KeypointDetectionResult:
        image = image_from_path(input)
        tensor, scale = self._preprocess(image)
        output = self.sess.run(None, {self.input_name: tensor})
        return self._postprocess(output, original_img=image, scale=scale)

    def _preprocess(self, input: str | np.ndarray) -> tuple[np.ndarray, float]:
        image = image_from_path(input)
        height, width = image.shape[:2]
        scale = min(self.height / height, self.width / width)
        width, height = max(1, int(width * scale)), max(1, int(height * scale))
        padded = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        padded[:height, :width] = cv2.resize(image, (width, height))
        return standard_preprocess(padded, standardize=False), scale

    def _postprocess(
        self, output: list[np.ndarray], *, original_img: np.ndarray, scale: float
    ) -> KeypointDetectionResult:
        normalized, descriptors, scores = output
        keypoints = (normalized + 1) * np.array([self.width, self.height]) / (2 * scale)
        return KeypointDetectionResult(
            original_img=original_img,
            keypoints=keypoints.astype(np.float32),
            normalized_keypoints=normalized,
            scores=scores,
            descriptors=descriptors,
        )


class ALIKEDLightGlue(Inferencer):
    """Detect local features and match them between two images."""

    def __init__(
        self,
        identifier: str | None = None,
        *,
        aliked_onnx_path: str | None = None,
        lightglue_onnx_path: str | None = None,
        conf_thresh: float = 0.2,
        device: str = "cpu",
        cuda: bool | None = None,
    ) -> None:
        self.aliked = ALIKED(identifier, onnx_path=aliked_onnx_path, device=device, cuda=cuda)
        self.lightglue = LightGlue(
            onnx_path=lightglue_onnx_path, conf_thresh=conf_thresh, device=device, cuda=cuda
        )

    def __call__(self, input: str | np.ndarray, *, target: str | np.ndarray) -> ImageMatchingResult:
        return self._postprocess(self._preprocess(input, target=target))

    def _preprocess(
        self, input: str | np.ndarray, *, target: str | np.ndarray
    ) -> tuple[KeypointDetectionResult, KeypointDetectionResult]:
        return self.aliked(input), self.aliked(target)

    def _postprocess(
        self, output: tuple[KeypointDetectionResult, KeypointDetectionResult]
    ) -> ImageMatchingResult:
        source, target = output
        return self.lightglue(source, target=target)

    @staticmethod
    def transform_image(
        source_img: np.ndarray,
        target_img: np.ndarray,
        source_keypoints: np.ndarray,
        target_keypoints: np.ndarray,
    ) -> tuple[bool, np.ndarray]:
        """Warp the target image into the source image's coordinate frame."""
        if len(source_keypoints) < 4:
            return False, target_img
        matrix, _ = cv2.findHomography(
            np.asarray(target_keypoints, dtype=np.float32),
            np.asarray(source_keypoints, dtype=np.float32),
            cv2.RANSAC,
            5.0,
        )
        if matrix is None:
            return False, target_img
        return True, cv2.warpPerspective(target_img, matrix, source_img.shape[1::-1])
