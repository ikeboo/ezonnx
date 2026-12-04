from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from ezonnx import DepthAnythingV2, DepthResult, ZipDepth


@pytest.mark.parametrize(
    ("model_cls", "args", "output_shape"),
    [(DepthAnythingV2, ("small",), (1, 2, 3)), (ZipDepth, (), (1, 1, 2, 3))],
)
def test_depth_models_return_the_same_result(monkeypatch, model_cls, args, output_shape):
    native = np.array([[4, 5, 6], [8, 9, 10]], dtype=np.float32)

    class Session:
        def get_inputs(self):
            return [SimpleNamespace(name="input")]

        def run(self, output_names, feed):
            assert feed["input"].dtype == np.float32
            return [native.reshape(output_shape)]

    monkeypatch.setattr(model_cls, "_compile_from_path", lambda *args, **kwargs: Session())
    image = np.zeros((5, 8, 3), dtype=np.uint8)

    result = model_cls(*args, onnx_path="model.onnx", size=64)(image)

    assert type(result) is DepthResult
    assert result.original_img is image
    np.testing.assert_array_equal(
        result.inverse_depth, cv2.resize(native, (8, 5), interpolation=cv2.INTER_LINEAR)
    )
    assert result.inverse_depth.dtype == np.float32
    norm = result.normalized_inverse_depth
    assert norm.shape == (5, 8)
    assert norm.min() == 0 and norm.max() == 1
    assert result.visualized_img.shape == image.shape
    assert result.visualized_img.dtype == np.uint8
    gray = np.rint(norm * 255).astype(np.uint8)
    expected = cv2.applyColorMap(gray, cv2.COLORMAP_PLASMA)
    np.testing.assert_array_equal(result.visualized_img, expected)


def test_depth_result_accepts_a_single_pixel_and_constant_output():
    image = np.zeros((2, 3, 3), dtype=np.uint8)
    result = DepthResult.from_prediction(image, np.array([[4]], dtype=np.float16))
    assert result.inverse_depth.dtype == np.float32
    assert np.all(result.inverse_depth == 4)
    assert not np.any(result.normalized_inverse_depth)
    expected = cv2.applyColorMap(np.zeros(image.shape[:2], dtype=np.uint8), cv2.COLORMAP_PLASMA)
    np.testing.assert_array_equal(result.visualized_img, expected)


def test_depth_result_rejects_non_singleton_batch():
    with pytest.raises(ValueError, match="Expected inverse depth"):
        DepthResult.from_prediction(
            np.zeros((2, 3, 3), dtype=np.uint8), np.zeros((2, 5, 6), dtype=np.float32)
        )
