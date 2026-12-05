import sys
from types import SimpleNamespace

import pytest
from onnxruntime.capi.onnxruntime_pybind11_state import EPFail

from ezonnx import GazeDetector, ZipDepth
from ezonnx.core import inferencer
from ezonnx.models import gazedetector

CPU = "CPUExecutionProvider"
WEBGPU = "WebGpuExecutionProvider"


@pytest.mark.parametrize("device", ["cpu", "webgpu"])
def test_cpu_session_works_without_the_plugin(monkeypatch, device):
    monkeypatch.setitem(sys.modules, "onnxruntime_ep_webgpu", None)
    monkeypatch.setattr(
        inferencer.ort, "InferenceSession", lambda path, **kwargs: kwargs["providers"]
    )
    model = object.__new__(ZipDepth)
    assert model._compile_from_path("model.onnx", device=device) == [CPU]


@pytest.fixture
def webgpu(monkeypatch):
    gpu = SimpleNamespace(ep_name=WEBGPU, device=SimpleNamespace(type="gpu"))
    plugin = SimpleNamespace(get_library_path=lambda: "plugin", get_ep_name=lambda: WEBGPU)
    registers = []

    class SessionOptions:
        devices = ()
        intra_op_num_threads = 0

        def add_provider_for_devices(self, devices, options):
            self.devices = tuple(devices)

    monkeypatch.setitem(sys.modules, "onnxruntime_ep_webgpu", plugin)
    monkeypatch.delenv("EZONNX_WEBGPU_VERBOSE", raising=False)
    monkeypatch.setattr(inferencer, "_webgpu_registered", False)
    monkeypatch.setattr(
        inferencer.ort, "register_execution_provider_library",
        lambda name, path: registers.append(path), raising=False,
    )
    monkeypatch.setattr(inferencer.ort, "get_ep_devices", lambda: [gpu], raising=False)
    monkeypatch.setattr(
        inferencer.ort, "OrtHardwareDeviceType", SimpleNamespace(GPU="gpu"), raising=False
    )
    monkeypatch.setattr(inferencer.ort, "SessionOptions", SessionOptions)
    return gpu, registers


@pytest.mark.parametrize("failure", ["no_gpu", "session_creation", "provider_omitted"])
def test_webgpu_initialization_falls_back_to_clean_cpu_options(
    monkeypatch, webgpu, caplog, failure
):
    gpu, registers = webgpu
    if failure == "no_gpu":
        gpu.device.type = "cpu"
    calls = []

    def make_options():
        options = inferencer.ort.SessionOptions()
        options.intra_op_num_threads = 1
        return options

    def create_session(path, *, sess_options, providers=None, **kwargs):
        assert sess_options.log_severity_level == 4
        calls.append((path, sess_options.devices, sess_options.intra_op_num_threads, providers))
        if sess_options.devices and failure == "session_creation":
            raise RuntimeError("adapter initialization failed")
        return SimpleNamespace(get_providers=lambda: [CPU])

    monkeypatch.setattr(inferencer.ort, "InferenceSession", create_session)
    model = object.__new__(ZipDepth)
    session = model._compile_from_path(
        "model.onnx", device="webgpu", cuda=True, make_session_options=make_options
    )

    assert session.get_providers() == [CPU]
    gpu_attempt = [] if failure == "no_gpu" else [("model.onnx", (gpu,), 1, None)]
    assert calls == gpu_attempt + [("model.onnx", (), 1, [CPU])]
    assert registers == ["plugin"]
    assert caplog.messages == [
        "ZipDepth: Falling back to CPU because WebGPU is unavailable (model.onnx)."
    ]
    assert not caplog.records[0].exc_info


@pytest.mark.parametrize("verbose", [False, True])
def test_inference_retries_on_cpu_with_plugin_registered_once(
    monkeypatch, webgpu, caplog, verbose
):
    gpu, registers = webgpu
    calls = []
    if verbose:
        monkeypatch.setenv("EZONNX_WEBGPU_VERBOSE", "1")

    def fail(*args):
        raise EPFail("WebGPU device was lost")

    def create_session(path, *, sess_options, providers=None, **kwargs):
        assert sess_options.log_severity_level == (0 if verbose else 4)
        calls.append((path, sess_options.devices, providers))
        if sess_options.devices:
            assert kwargs["enable_fallback"] is False
            return SimpleNamespace(get_providers=lambda: [WEBGPU, CPU], run=fail)
        return SimpleNamespace(get_providers=lambda: [CPU], run=lambda _, feed: [feed["x"]])

    monkeypatch.setattr(inferencer.ort, "InferenceSession", create_session)
    model = object.__new__(ZipDepth)
    first = model._compile_from_path("first.onnx", device="webgpu")
    second = model._compile_from_path("second.onnx", device="webgpu")
    assert first.get_providers() == second.get_providers() == [WEBGPU, CPU]
    assert first.run(None, {"x": 1}) == [1]
    assert first.run(None, {"x": 2}) == [2]
    assert first.get_providers() == [CPU]
    assert second.get_providers() == [WEBGPU, CPU]
    assert calls == [
        ("first.onnx", (gpu,), None),
        ("second.onnx", (gpu,), None),
        ("first.onnx", (), [CPU]),
    ]
    assert registers == ["plugin"]
    assert caplog.messages == [
        "ZipDepth: Falling back to CPU because WebGPU is unavailable (first.onnx)."
    ]
    assert ("WebGPU device was lost" in caplog.text) == verbose
    assert bool(caplog.records[0].exc_info) == verbose


def test_gaze_fallback_identifies_the_submodel(monkeypatch, webgpu, caplog):
    def create_session(path, *, sess_options, providers=None, **kwargs):
        if sess_options.devices and path == "custom.onnx":
            raise RuntimeError("head pose could not initialize")
        return SimpleNamespace(
            get_providers=lambda: [WEBGPU, CPU] if sess_options.devices else providers,
            get_inputs=lambda: [SimpleNamespace(name="input")],
        )

    monkeypatch.setattr(gazedetector, "YuNet", lambda **kwargs: None)
    monkeypatch.setattr(inferencer.ort, "InferenceSession", create_session)
    model = GazeDetector(
        gaze_onnx_path="gaze.onnx",
        head_pose_onnx_path="custom.onnx",
        landmarks_onnx_path="landmarks.onnx",
        eye_state_onnx_path="eye-state.onnx",
        device="webgpu",
    )

    assert model.head_pose_model.get_providers() == [CPU]
    for session in (model.gaze_model, model.landmarks_model, model.eye_state_model):
        assert session.get_providers() == [WEBGPU, CPU]
    assert caplog.messages == [
        "GazeDetector>head-pose: Falling back to CPU because WebGPU is unavailable."
    ]
