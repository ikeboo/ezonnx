from __future__ import annotations

import cv2
import numpy as np

from .result import ImageResult


class DepthResult(ImageResult):
    """Result for relative monocular depth estimation.

    `inverse_depth` is a float32 (H, W) map at the original image resolution.
    Its values are unnormalized model predictions: larger means nearer, and
    the scale is not a physical distance. `visualized_img` uses the Plasma
    colormap and is a uint8 BGR image.
    """

    inverse_depth: np.ndarray

    @classmethod
    def from_prediction(cls, original_img: np.ndarray, prediction: np.ndarray) -> DepthResult:
        """Remove singleton batch/channel axes and resize the inverse-depth map."""
        prediction = np.asarray(prediction, dtype=np.float32)
        if prediction.ndim not in (2, 3, 4) or any(axis != 1 for axis in prediction.shape[:-2]):
            raise ValueError(
                "Expected inverse depth with shape (H, W), (1, H, W), or (1, 1, H, W)."
            )
        inverse_depth = prediction.reshape(prediction.shape[-2:])
        height, width = original_img.shape[:2]
        if inverse_depth.shape != (height, width):
            inverse_depth = cv2.resize(
                inverse_depth, (width, height), interpolation=cv2.INTER_LINEAR
            )
        return cls(original_img=original_img, inverse_depth=inverse_depth)

    @property
    def normalized_inverse_depth(self) -> np.ndarray:
        """Per-image min-max normalized inverse depth in [0, 1]."""
        low = self.inverse_depth.min()
        high = self.inverse_depth.max()
        if high == low:
            return np.zeros_like(self.inverse_depth)
        return (self.inverse_depth - low) / (high - low)

    def _visualize(self) -> np.ndarray:
        gray = np.rint(self.normalized_inverse_depth * 255).astype(np.uint8)
        return cv2.applyColorMap(gray, cv2.COLORMAP_PLASMA)


class MoGe3Result(DepthResult):
    """Metric geometry from MoGe-3, aligned to the original image.

    Depth and camera-space points are in meters; invalid entries are +inf.
    Invalid normals and inverse depth are zero. Intrinsics are normalized to
    the image dimensions: multiply row 0 by width and row 1 by height to
    obtain pixel-space intrinsics.
    """

    depth: np.ndarray
    points: np.ndarray
    normals: np.ndarray
    mask: np.ndarray
    intrinsics: np.ndarray

    @property
    def normalized_inverse_depth(self) -> np.ndarray:
        output = np.zeros_like(self.inverse_depth)
        valid = self.inverse_depth[self.mask]
        if valid.size and valid.max() > valid.min():
            output[self.mask] = (valid - valid.min()) / (valid.max() - valid.min())
        return output

    def _visualize(self) -> np.ndarray:
        image = super()._visualize()
        image[~self.mask] = 0
        return image
