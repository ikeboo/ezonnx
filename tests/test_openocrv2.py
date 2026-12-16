import json
from types import SimpleNamespace

import numpy as np
import pytest

from ezonnx import OCRResult, OpenOCRv2
from ezonnx.models.openocrv2 import _decode_ctc, _detection_input, _keep_box_indices


def test_plate_detection_input_is_rectangular():
    image = np.zeros((160, 320, 3), np.uint8)
    inp, scale, content = _detection_input(image, 384)
    assert inp.shape == (1, 3, 192, 384)
    assert scale == (1.2, 1.2)
    assert content == (192, 384)


@pytest.mark.parametrize(
    "shape, content, canvas",
    [
        ((17, 31), (17, 31), (32, 32)),
        ((161, 321), (161, 321), (192, 352)),
        ((1600, 640), (1600, 640), (1600, 640)),
        ((810, 2000), (648, 1600), (672, 1600)),
        ((2000, 810), (1600, 648), (1600, 672)),
    ],
)
def test_auto_detection_input(shape, content, canvas):
    tensor, scale, actual = _detection_input(np.zeros((*shape, 3), np.uint8))
    h, w = content
    assert actual == content
    assert scale == (w / shape[1], h / shape[0])
    assert tensor.shape == (1, 3, *canvas)
    assert np.all(tensor[:, :, :h, :w] != 0)
    assert not tensor[:, :, h:, :].any()
    assert not tensor[:, :, :, w:].any()


def test_auto_detection_fits_fixed_canvas_without_upscaling():
    image = np.zeros((45, 90, 3), np.uint8)
    tensor, scale, content = _detection_input(image, None, fixed_shape=(96, 128))
    assert tensor.shape == (1, 3, 96, 128)
    assert scale == (1, 1)
    assert content == (45, 90)
    assert _detection_input(image, fixed_shape=(32, 96))[2] == (32, 64)


@pytest.mark.parametrize("size", [True, False, 0, -32, 31, 400, 64.0, "64"])
def test_invalid_det_size(size):
    with pytest.raises(ValueError, match="det_size.*multiple of 32"):
        OpenOCRv2(det_size=size)


def test_nested_word_is_suppressed_without_losing_the_full_line():
    line = np.array([[227, 115], [477, 113], [477, 146], [227, 148]])
    word = np.array([[234, 125], [285, 125], [285, 146], [234, 146]])
    boxes = [word, line]
    assert _keep_box_indices(boxes, [0.46, 0.85], 0.3) == [1]
    assert _keep_box_indices(boxes, [0.46, 0.85], 0.3, coverage_threshold=None) == [1, 0]
    assert _keep_box_indices(boxes, [0.9, 0.85], 0.3) == [0, 1]


def test_iou_and_candidate_coverage_have_independent_thresholds():
    box = np.array([[0, 0], [30, 0], [30, 10], [0, 10]])
    boxes = [box, box + (10, 0)]  # IoU = 1/2, candidate coverage = 2/3
    assert _keep_box_indices(boxes, [0.9, 0.8], 0.5) == [0]
    assert _keep_box_indices(boxes, [0.9, 0.8], 0.51) == [0, 1]
    assert _keep_box_indices(boxes, [0.9, 0.8], 0.51, coverage_threshold=0.65) == [0]


@pytest.mark.parametrize("threshold", [0, -0.1, 1.1])
def test_invalid_coverage_threshold(threshold):
    with pytest.raises(ValueError, match="coverage_threshold"):
        OpenOCRv2(coverage_threshold=threshold)


def test_ctc_collapses_only_consecutive_repeats_and_blanks():
    probs = np.eye(4, dtype=np.float32)[[0, 1, 1, 0, 1, 2]][None]
    assert _decode_ctc(probs, ["blank", "1", "東", "2"]) == ("11東", 1.0)


@pytest.mark.parametrize("identifier", [None, "ar"])
def test_local_openocr_returns_shared_result_with_overlapping_detections(
    monkeypatch, tmp_path, identifier
):
    vocab = ["</s>", "東", "1", "2", "<s>", "<pad>"] if identifier else ["blank", "東", "1", "2"]
    dictionary = tmp_path / "chars.json"
    dictionary.write_text(json.dumps(vocab), encoding="utf-8")
    loaded, decoder_tokens, det_shapes = [], [], []

    def compile_model(_, path, **options):
        assert options["device"] == "cpu"
        loaded.append(path)
        if path == "det.onnx":

            def run(_outs, feed):
                h, w = feed["x"].shape[-2:]
                det_shapes.append((h, w))
                logits = np.full((1, 1, h // 4, w // 4), -30, dtype=np.float32)
                logits[0, 0, 3, [2, 3, 9]] = [9, 10, 11]
                coeff = np.ones_like(logits)
                basis = np.array([[-1, -1, 2, -1, 2, 2, -1, 2]], dtype=np.float32)
                return [logits, logits, coeff, basis]
        elif path == "decoder.onnx":

            def run(_outs, feed):
                length = feed["past"].shape[2]
                decoder_tokens.append(feed["x"].item())
                winners = [1, 1, 0]
                probs = np.eye(4, dtype=np.float32)[winners[length]][None]
                return [probs, np.zeros((1, 1, length + 1, 4), np.float32)]

            return SimpleNamespace(
                get_inputs=lambda: [
                    SimpleNamespace(name=name, shape=(1, 1, "steps", 4))
                    for name in ("x", "memory", "past")
                ],
                run=run,
            )
        elif path == "encoder.onnx":

            def run(_outs, _feed):
                return [np.zeros((1, 4, 4), np.float32)]
        else:

            def run(_outs, _feed):
                return [np.eye(4, dtype=np.float32)[[1, 1, 0, 2]][None]]

        return SimpleNamespace(
            get_inputs=lambda: [SimpleNamespace(name="x", shape=(1, 3, "h", "w"))],
            run=run,
        )

    monkeypatch.setattr(OpenOCRv2, "_compile_from_path", compile_model)
    monkeypatch.setattr(OpenOCRv2, "_download_and_compile", lambda *_a, **_k: pytest.fail("no HF"))
    rec = (
        {"encoder_onnx_path": "encoder.onnx", "decoder_onnx_path": "decoder.onnx"}
        if identifier
        else {"rec_onnx_path": "rec.onnx"}
    )
    model = OpenOCRv2(identifier, det_onnx_path="det.onnx", dict_path=dictionary, **rec)
    image = np.zeros((32, 64, 3), np.uint8)
    result = model(image)
    assert det_shapes == [(32, 64)]
    assert isinstance(result, OCRResult)
    assert result.original_img is image
    assert result.visualized_img.shape == image.shape
    assert result.boxes.shape == (2, 4, 2)
    assert result.scores.tolist() == [1, 1]
    assert len(result.crops) == 2
    if identifier:
        assert loaded == ["det.onnx", "encoder.onnx", "decoder.onnx"]
        assert result.texts == ["東東", "東東"]
        assert decoder_tokens == [4, 1, 1, 4, 1, 1]
    else:
        assert loaded == ["det.onnx", "rec.onnx"]
        assert result.texts == ["東1", "東1"]
    model.det_conf_thresh = 1
    empty = model(image)
    assert empty.boxes.shape == (0, 4, 2) and empty.scores.size == 0

    model.det_size = 128
    model(image, det_size=96)
    model(image, det_size=None)
    with pytest.raises(ValueError, match="det_size.*multiple of 32"):
        model(image, det_size=97)
    model(image)
    assert det_shapes[2:] == [(64, 96), (32, 64), (64, 128)]
