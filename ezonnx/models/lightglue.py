import numpy as np

from ..core.inferencer import Inferencer
from ..data_classes.image_matching import ImageMatchingResult
from ..data_classes.keypoint_detection import KeypointDetectionResult


class LightGlue(Inferencer):
    """Match local features stored in two KeypointDetectionResult objects."""

    def __init__(
        self,
        identifier: str | None = None,
        *,
        onnx_path: str | None = None,
        conf_thresh: float = 0.2,
        device: str = "cpu",
        cuda: bool | None = None,
    ) -> None:
        if onnx_path is None:
            identifier = "aliked" if identifier is None else identifier
            self._check_identifier(identifier, ("aliked",))
            self.sess = self._download_and_compile(
                "bukuroo/LightGlue-ONNX", f"lightglue_{identifier}.onnx", device=device, cuda=cuda
            )
        else:
            self.sess = self._compile_from_path(onnx_path, device=device, cuda=cuda)
        self.conf_thresh = conf_thresh

    def __call__(
        self, input: KeypointDetectionResult, *, target: KeypointDetectionResult
    ) -> ImageMatchingResult:
        output = self.sess.run(None, self._preprocess(input, target=target))
        return self._postprocess(output, source=input, target=target)

    def _preprocess(
        self, input: KeypointDetectionResult, *, target: KeypointDetectionResult
    ) -> dict[str, np.ndarray]:
        return {
            "kpts0": input.normalized_keypoints[None],
            "kpts1": target.normalized_keypoints[None],
            "desc0": input.descriptors[None],
            "desc1": target.descriptors[None],
        }

    def _postprocess(
        self,
        output: list[np.ndarray],
        *,
        source: KeypointDetectionResult,
        target: KeypointDetectionResult,
    ) -> ImageMatchingResult:
        matches, scores = output
        matches = np.asarray(matches, dtype=np.int64).reshape(-1, 2)
        scores = scores.reshape(-1)
        keep = scores >= self.conf_thresh
        matches = matches[keep]
        return ImageMatchingResult(
            original_img=source.original_img,
            target_img=target.original_img,
            matches=matches,
            keypoints=source.keypoints[matches[:, 0]],
            target_keypoints=target.keypoints[matches[:, 1]],
            scores=scores[keep],
        )
