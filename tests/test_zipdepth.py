from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from ezonnx import DepthResult, ZipDepth


class FakeSession:
    def get_inputs(self):
        return [SimpleNamespace(name="pixel_values")]

    def run(self, names, feed):
        assert names == ["predicted_depth"]
        tensor = self.tensor = feed["pixel_values"]
        height, width = tensor.shape[-2:]
        self.output = np.linspace(2, 4, height * width, dtype=np.float32).reshape(
            1, 1, height, width
        )
        return [self.output]


@pytest.mark.parametrize("identifier", [None, "default"])
def test_hugging_face_weights(identifier):
    sess = FakeSession()
    with patch.object(ZipDepth, "_download_and_compile", return_value=sess) as download:
        model = ZipDepth(identifier, cuda=False)
    download.assert_called_once_with(
        "bukuroo/ZipDepth-ONNX", "zipdepth_default.onnx", device="cpu", cuda=False
    )
    assert model.sess is sess


@pytest.mark.parametrize("from_path", [False, True])
def test_local_inference_contract(tmp_path, from_path):
    sess = FakeSession()
    with patch.object(ZipDepth, "_compile_from_path", return_value=sess) as compile_model:
        model = ZipDepth(onnx_path="arbitrary_name.onnx", size=128, device="webgpu")
    compile_model.assert_called_once_with("arbitrary_name.onnx", device="webgpu", cuda=None)
    image = np.full((75, 150, 3), (32, 64, 128), dtype=np.uint8)
    path = str(tmp_path / "input.png")
    assert cv2.imwrite(path, image)

    result = model(path if from_path else image)
    assert isinstance(result, DepthResult)

    assert sess.tensor.shape == (1, 3, 64, 128)
    assert sess.tensor.dtype == np.float32
    assert sess.tensor.flags.c_contiguous
    np.testing.assert_allclose(sess.tensor[0, :, 0, 0], np.array([128, 64, 32]) / 255)
    assert result.inverse_depth.shape == result.normalized_inverse_depth.shape == (75, 150)
    expected = cv2.resize(sess.output[0, 0], (150, 75), interpolation=cv2.INTER_LINEAR)
    np.testing.assert_array_equal(result.inverse_depth, expected)
    assert result.normalized_inverse_depth.dtype == np.float32
    assert result.normalized_inverse_depth.min() == 0
    assert result.normalized_inverse_depth.max() == 1
    assert result.visualized_img.shape == image.shape
    assert result.visualized_img.dtype == np.uint8
    np.testing.assert_array_equal(result.original_img, image)


def test_constant_output():
    sess = FakeSession()
    with patch.object(ZipDepth, "_compile_from_path", return_value=sess):
        model = ZipDepth(onnx_path="model.onnx")
    image = np.zeros((33, 46, 3), dtype=np.uint8)
    result = model._postprocess(np.full((1, 1, 32, 64), 4, dtype=np.float32), original_img=image)
    assert np.all(result.inverse_depth == 4)
    assert not np.any(result.normalized_inverse_depth)
    expected = cv2.applyColorMap(np.zeros(image.shape[:2], dtype=np.uint8), cv2.COLORMAP_PLASMA)
    np.testing.assert_array_equal(result.visualized_img, expected)


@pytest.mark.parametrize("size", [0, 63, 64.0])
def test_invalid_size(size):
    with pytest.raises(ValueError, match="multiple of 32"):
        ZipDepth(size=size)
