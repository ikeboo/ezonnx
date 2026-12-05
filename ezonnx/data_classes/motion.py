import numpy as np

from .result import Result


class MotionResult(Result):
    """2D input to MotionBERT and the corresponding 3D pose sequence in H36M order."""

    keypoints_2d: np.ndarray
    keypoints_3d: np.ndarray
