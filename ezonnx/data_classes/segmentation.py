import numpy as np

from ..ops.postprocess import draw_masks
from .result import ImageResult, Result


class SAMEmbeddingResult(Result):
    """Image embedding and high-resolution features used by the prompt decoder."""

    original_img: np.ndarray
    input_size: tuple[int, int]
    embedding: np.ndarray
    high_res_features: tuple[np.ndarray, np.ndarray]


class PromptSegmentationResult(ImageResult):
    """Prompted masks of shape (N, H, W), with one ID and score per mask."""

    masks: np.ndarray
    object_ids: np.ndarray
    scores: np.ndarray

    @classmethod
    def empty(cls, original_img: np.ndarray) -> "PromptSegmentationResult":
        return cls(
            original_img=original_img,
            masks=np.empty((0, *original_img.shape[:2]), dtype=bool),
            object_ids=np.empty(0, dtype=np.int64),
            scores=np.empty(0, dtype=np.float32),
        )

    def _visualize(self) -> np.ndarray:
        return draw_masks(
            self.original_img,
            dict(zip(self.object_ids.tolist(), self.masks)),
            draw_border=False,
        )
