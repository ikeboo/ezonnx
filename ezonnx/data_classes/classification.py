import numpy as np

from .result import Result


class ClassificationResult(Result):
    """Top class, its probability, and the raw scores for all classes."""

    original_img: np.ndarray
    class_id: int
    score: float
    logits: np.ndarray
