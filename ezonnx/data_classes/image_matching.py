import cv2
import numpy as np

from ..ops.postprocess import COLORS
from .result import ImageResult


class ImageMatchingResult(ImageResult):
    """Matched indices, image coordinates, and confidence scores for an image pair."""

    target_img: np.ndarray
    matches: np.ndarray
    keypoints: np.ndarray
    target_keypoints: np.ndarray
    scores: np.ndarray

    def _visualize(self) -> np.ndarray:
        height, width = self.original_img.shape[:2]
        target_height, target_width = self.target_img.shape[:2]
        image = np.zeros((max(height, target_height), width + target_width, 3), dtype=np.uint8)
        image[:height, :width] = self.original_img
        image[:target_height, width:] = self.target_img
        for index, ((x0, y0), (x1, y1)) in enumerate(zip(self.keypoints, self.target_keypoints)):
            color = tuple(COLORS[index % len(COLORS)])
            source = (int(x0), int(y0))
            target = (int(x1) + width, int(y1))
            cv2.circle(image, source, 4, color, -1)
            cv2.circle(image, target, 4, color, -1)
            cv2.line(image, source, target, color, 1)
        return image
