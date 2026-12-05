import logging
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from os import getenv
from pathlib import Path
from threading import Lock
from typing import Any

import onnxruntime as ort
from onnxruntime.capi.onnxruntime_pybind11_state import EPFail, Fail, RuntimeException

from ezonnx.core.downloader import get_weights
from ezonnx.data_classes.result import Result

_LOGGER = logging.getLogger(__name__)
_WEBGPU_LOCK = Lock()
_webgpu_registered = False
_CPU_PROVIDER = "CPUExecutionProvider"


def _webgpu_verbose() -> bool:
    return getenv("EZONNX_WEBGPU_VERBOSE") == "1"


def _webgpu_session_options(
    factory: Callable[[], ort.SessionOptions] | None, *, verbose: bool
) -> ort.SessionOptions:
    options = (factory or ort.SessionOptions)()
    # ONNX Runtime uses 0 for verbose logs and 4 for fatal messages only.
    options.log_severity_level = 0 if verbose else 4
    return options


class _WebGPUSession:
    def __init__(
        self,
        session: ort.InferenceSession,
        make_cpu_session: Callable[[], ort.InferenceSession],
        *,
        fallback_message: str,
        verbose: bool,
    ) -> None:
        self._session = session
        self._make_cpu_session: Callable[[], ort.InferenceSession] | None = make_cpu_session
        self._fallback_lock = Lock()
        self._fallback_message = fallback_message
        self._verbose = verbose

    def __getattr__(self, name: str) -> Any:
        return getattr(self._session, name)

    def run(self, *args: Any, **kwargs: Any) -> list[Any]:
        session = self._session
        try:
            return session.run(*args, **kwargs)
        except (EPFail, Fail, RuntimeException):
            with self._fallback_lock:
                if session is not self._session:
                    return self._session.run(*args, **kwargs)
                if self._make_cpu_session is None:
                    raise
                cpu_session = self._make_cpu_session()
                outputs = cpu_session.run(*args, **kwargs)
                self._session = cpu_session
                self._make_cpu_session = None
                _LOGGER.warning(self._fallback_message, exc_info=self._verbose)
                return outputs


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
    def _check_device(device: str) -> None:
        if device not in ("cpu", "webgpu"):
            raise ValueError(f"Invalid device {device!r}. Expected 'cpu' or 'webgpu'.")

    @staticmethod
    def _get_providers(cuda: bool | None = None) -> list[str]:
        if cuda and "CUDAExecutionProvider" in ort.get_available_providers():
            return ["CUDAExecutionProvider", _CPU_PROVIDER]
        return [_CPU_PROVIDER]

    @classmethod
    def _try_webgpu_session(
        cls,
        model: str | Path | Callable[[], str | bytes],
        *,
        make_session_options: Callable[[], ort.SessionOptions] | None = None,
        submodel_name: str | None = None,
    ) -> _WebGPUSession | None:
        global _webgpu_registered

        label = cls.__name__
        model_detail = ""
        if submodel_name:
            label = f"{label}>{submodel_name}"
        elif not callable(model):
            model_detail = f" ({Path(model).name})"
        fallback_message = (
            f"{label}: Falling back to CPU because WebGPU is unavailable{model_detail}."
        )
        verbose = _webgpu_verbose()
        try:
            import onnxruntime_ep_webgpu as webgpu_ep

            with _WEBGPU_LOCK:
                if not _webgpu_registered:
                    ort.register_execution_provider_library(
                        "ezonnx_webgpu", webgpu_ep.get_library_path()
                    )
                    _webgpu_registered = True

            ep_name = webgpu_ep.get_ep_name()
            gpu = next(
                (
                    device
                    for device in ort.get_ep_devices()
                    if device.ep_name == ep_name
                    and device.device.type == ort.OrtHardwareDeviceType.GPU
                ),
                None,
            )
            if gpu is None:
                raise RuntimeError("no compatible GPU was found")

            options = _webgpu_session_options(make_session_options, verbose=verbose)
            options.add_provider_for_devices([gpu], {})
            source = model() if callable(model) else str(model)
            session = ort.InferenceSession(source, sess_options=options, enable_fallback=False)
            if ep_name not in session.get_providers():
                raise RuntimeError("the session did not enable the WebGPU provider")
        except Exception:
            _LOGGER.warning(fallback_message, exc_info=verbose)
            return None

        def make_cpu_session() -> ort.InferenceSession:
            return ort.InferenceSession(
                source,
                sess_options=_webgpu_session_options(make_session_options, verbose=verbose),
                providers=[_CPU_PROVIDER],
                enable_fallback=False,
            )

        return _WebGPUSession(
            session, make_cpu_session, fallback_message=fallback_message, verbose=verbose
        )

    def _compile_from_path(
        self,
        onnx_path: str | Path,
        *,
        device: str = "cpu",
        cuda: bool | None = None,
        make_session_options: Callable[[], ort.SessionOptions] | None = None,
        submodel_name: str | None = None,
    ) -> ort.InferenceSession | _WebGPUSession:
        self._check_device(device)
        if device == "webgpu":
            session = self._try_webgpu_session(
                onnx_path,
                make_session_options=make_session_options,
                submodel_name=submodel_name,
            )
            if session is not None:
                return session

            options = _webgpu_session_options(make_session_options, verbose=_webgpu_verbose())
            return ort.InferenceSession(
                str(onnx_path),
                sess_options=options,
                providers=[_CPU_PROVIDER],
                enable_fallback=False,
            )

        providers = self._get_providers(cuda)
        options = None if make_session_options is None else make_session_options()
        return ort.InferenceSession(str(onnx_path), sess_options=options, providers=providers)

    def _download_and_compile(
        self,
        repo_id: str,
        filename: str,
        quantize: str | None = None,
        data: bool | str = False,
        *,
        device: str = "cpu",
        cuda: bool | None = None,
        submodel_name: str | None = None,
    ) -> ort.InferenceSession | _WebGPUSession:
        self._check_device(device)
        if quantize is not None:
            filename = f"{filename.removesuffix('.onnx')}_{quantize}.onnx"
        onnx_path = get_weights(repo_id, filename)
        if data:
            get_weights(repo_id, data if isinstance(data, str) else f"{filename}_data")
        return self._compile_from_path(
            onnx_path, device=device, cuda=cuda, submodel_name=submodel_name
        )

    @abstractmethod
    def __call__(self, input: Any, **kwargs: Any) -> Result:
        """Run inference on an input."""

    @abstractmethod
    def _preprocess(self, input: Any, **kwargs: Any) -> Any:
        """Prepare model inputs."""

    @abstractmethod
    def _postprocess(self, output: Any, **kwargs: Any) -> Result:
        """Convert model outputs to a result."""
