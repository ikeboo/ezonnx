import numpy as np

from ..ops.postprocess import draw_kpts
from .result import ImageResult


class KeypointDetectionResult(ImageResult):
    """Image keypoints, normalized model coordinates, scores, and descriptors."""

    keypoints: np.ndarray
    normalized_keypoints: np.ndarray
    scores: np.ndarray
    descriptors: np.ndarray

    def _visualize(self) -> np.ndarray:
        return draw_kpts(self.original_img, self.keypoints, self.scores)
