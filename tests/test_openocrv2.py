import json
from types import SimpleNamespace

import numpy as np
import pytest

from ezonnx import OCRResult, OpenOCRv2
from ezonnx.models.openocrv2 import _decode_ctc, _detection_input


def test_plate_detection_input_is_rectangular():
    image = np.zeros((160, 320, 3), np.uint8)
    inp, scale, content = _detection_input(image, 384)
    assert inp.shape == (1, 3, 192, 384)
    assert scale == (1.2, 1.2)
    assert content == (192, 384)
    assert _detection_input(image, 400)[0].shape == (1, 3, 224, 416)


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
    loaded, decoder_tokens = [], []

    def compile_model(_, path, **options):
        assert options["device"] == "cpu"
        loaded.append(path)
        if path == "det.onnx":

            def run(_outs, feed):
                assert feed["x"].shape == (1, 3, 32, 64)
                logits = np.full((1, 1, 8, 16), -30, dtype=np.float32)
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
    model = OpenOCRv2(
        identifier, det_onnx_path="det.onnx", dict_path=dictionary, det_size=64, **rec
    )
    image = np.zeros((32, 64, 3), np.uint8)
    result = model(image)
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
