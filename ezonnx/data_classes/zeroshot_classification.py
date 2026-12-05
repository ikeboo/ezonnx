import numpy as np

from .feature_extraction import FeatureExtractionResult


class ZeroshotClassificationResult(FeatureExtractionResult):
    """Image features and a matching score for each candidate text."""

    texts: list[str]
    scores: np.ndarray
    logits: np.ndarray
    text_tokens: np.ndarray
    text_features: np.ndarray

    @property
    def class_id(self) -> int:
        return int(np.argmax(self.scores))

    @property
    def score(self) -> float:
        return float(self.scores[self.class_id])

    @property
    def label(self) -> str:
        return self.texts[self.class_id]
