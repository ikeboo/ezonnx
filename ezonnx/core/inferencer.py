from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import onnxruntime as ort

from ezonnx.core.downloader import get_weights
from ezonnx.data_classes.result import Result


class Inferencer(ABC):
    """Base class for ONNX inferencers."""

    @staticmethod
    def _check_identifier(identifier: str | None, supported: Sequence[str]) -> None:
        if identifier not in supported:
            choices = ", ".join(supported)
            raise ValueError(f"Choose an identifier from {choices}; received {identifier!r}.")

    @staticmethod
    def _check_quantize(quantize: str | None, supported: Sequence[str | None]) -> None:
        if quantize not in supported:
            raise ValueError(f"Invalid quantization {quantize!r}. Expected one of {supported}.")

    @staticmethod
    def _get_providers(cuda: bool = True) -> list[str]:
        if cuda and "CUDAExecutionProvider" in ort.get_available_providers():
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]

    def _compile_from_path(self, onnx_path: str | Path, cuda: bool = True) -> ort.InferenceSession:
        return ort.InferenceSession(str(onnx_path), providers=self._get_providers(cuda))

    def _download_and_compile(
        self,
        repo_id: str,
        filename: str,
        quantize: str | None = None,
        data: bool | str = False,
        cuda: bool = True,
    ) -> ort.InferenceSession:
        if quantize is not None:
            filename = f"{filename.removesuffix('.onnx')}_{quantize}.onnx"
        onnx_path = get_weights(repo_id, filename)
        if data:
            get_weights(repo_id, data if isinstance(data, str) else f"{filename}_data")
        return self._compile_from_path(onnx_path, cuda=cuda)

    @abstractmethod
    def __call__(self, input: Any, **kwargs: Any) -> Result:
        """Run inference on an input."""

    @abstractmethod
    def _preprocess(self, input: Any, **kwargs: Any) -> Any:
        """Prepare model inputs."""

    @abstractmethod
    def _postprocess(self, output: Any, **kwargs: Any) -> Result:
        """Convert model outputs to a result."""
