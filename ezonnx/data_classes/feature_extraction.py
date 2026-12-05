import cv2
import numpy as np

from ..ops.pca import create_pca_img
from .result import ImageResult


class FeatureExtractionResult(ImageResult):
    """Patch and class tokens with PCA visualizations at the source resolution."""

    size: int
    patch: int
    patch_tokens: np.ndarray
    class_token: np.ndarray | None = None

    def _visualize(self) -> np.ndarray:
        return cv2.cvtColor(self.pca_img_rgb, cv2.COLOR_RGB2BGR)

    @property
    def pca_img_rgb(self) -> np.ndarray:
        image = create_pca_img(self.size // self.patch, self.patch_tokens, n_components=3)
        return cv2.resize(image, self.original_img.shape[1::-1])

    @property
    def pca_img_gray(self) -> np.ndarray:
        image = create_pca_img(self.size // self.patch, self.patch_tokens, n_components=1)
        return cv2.resize(image, self.original_img.shape[1::-1])
