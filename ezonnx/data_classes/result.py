from abc import ABC, abstractmethod

import numpy as np
from pydantic import BaseModel, ConfigDict


class Result(BaseModel):
    """Base class for inference results."""

    model_config = ConfigDict(arbitrary_types_allowed=True)


class ImageResult(Result, ABC):
    """Inference result with the source image and its BGR visualization."""

    original_img: np.ndarray

    @property
    def visualized_img(self) -> np.ndarray:
        """Return the visualization as a BGR image."""
        return self._visualize()

    @abstractmethod
    def _visualize(self) -> np.ndarray:
        """Render the result."""
