from inspect import Parameter, signature
from types import SimpleNamespace

import numpy as np
import pytest

import ezonnx
from ezonnx.models.ppocr import inferencer as ppocr_module
from ezonnx.models.siglip2 import AutoTokenizer


def test_public_inferencer_signatures():
    for value in vars(ezonnx).values():
        if not isinstance(value, type) or not issubclass(value, ezonnx.Inferencer):
            continue
        if value is ezonnx.Inferencer:
            continue

        device = signature(value).parameters["device"]
        assert device.kind == Parameter.KEYWORD_ONLY and device.default == "cpu", value.__name__
        positional = [
            p.name
            for p in signature(value).parameters.values()
            if p.kind == Parameter.POSITIONAL_OR_KEYWORD
        ]
        assert positional in ([], ["identifier"]), value.__name__
        for method, name in (
            ("__call__", "input"),
            ("_preprocess", "input"),
            ("_postprocess", "output"),
        ):
            params = list(signature(getattr(value, method)).parameters)
            first = params[1] if params[0] == "self" else params[0]
            assert first == name, (value.__name__, method)


@pytest.mark.parametrize("model_cls", [ezonnx.SAM2, ezonnx.EdgeTAM])
def test_prompt_models_use_local_weights_and_share_the_same_result(monkeypatch, model_cls):
    encoder = model_cls.encoder_class
    decoder = model_cls.decoder_class
    loaded = []
    embedding, high_res_0, high_res_1 = [np.full((1, 1, 1, 1), i) for i in (2, 3, 4)]

    def local(_, path, **kwargs):
        assert kwargs["device"] == "webgpu"
        loaded.append(path)
        if path == "first.onnx":
            features = (
                [embedding, high_res_0, high_res_1, np.zeros_like(embedding)]
                if model_cls is ezonnx.EdgeTAM
                else [high_res_0, high_res_1, embedding]
            )
            return SimpleNamespace(
                get_inputs=lambda: [SimpleNamespace(name="image", shape=(1, 3, 32, 48))],
                run=lambda _, feed: features,
            )

        input_count = 8 if model_cls is ezonnx.SAM2 else 7

        def run(_, feed):
            np.testing.assert_array_equal(feed["0"], embedding)
            np.testing.assert_array_equal(feed["1"], high_res_0)
            np.testing.assert_array_equal(feed["2"], high_res_1)
            assert feed["3"].dtype == np.float32
            scores = np.array([[0.3, 0.9]], dtype=np.float32)
            masks = np.array([[[[-1, -1]], [[1, 1]]]], dtype=np.float32)
            return [masks, scores]

        return SimpleNamespace(
            get_inputs=lambda: [SimpleNamespace(name=str(i)) for i in range(input_count)],
            run=run,
        )

    def unexpected_download(*args, **kwargs):
        pytest.fail("Local weights must bypass downloads")

    for cls in (encoder, decoder):
        monkeypatch.setattr(cls, "_compile_from_path", local)
        monkeypatch.setattr(cls, "_download_and_compile", unexpected_download)
    model = model_cls(
        encoder_onnx_path="first.onnx", decoder_onnx_path="second.onnx", device="webgpu"
    )
    image = np.zeros((16, 60, 3), dtype=np.uint8)
    points = np.array([[10, 4]], dtype=np.int32)

    result = model(input=image, points=points)
    assert type(result) is ezonnx.PromptSegmentationResult
    assert result.original_img is image
    assert result.masks.dtype == bool
    assert result.masks.shape == (1, 16, 60) and result.masks.all()
    assert result.visualized_img.shape == image.shape
    np.testing.assert_array_equal(points, [[10, 4]])

    model.set_image(image)
    assert model.set_point((10, 4), object_id=101).object_ids.tolist() == [101]
    assert model.remove_point((10, 4), object_id=101).masks.shape == (0, 16, 60)
    new_image = np.zeros((32, 60, 3), dtype=np.uint8)
    model.set_image(new_image)
    assert model.get_result().masks.shape == (0, 32, 60)
    assert loaded == ["first.onnx", "second.onnx"]


def test_ocr_local_bundle_runs_without_hub(monkeypatch):
    loaded = []
    monkeypatch.setattr(
        ezonnx.PPOCR, "_compile_from_path", lambda _, path, **kw: loaded.append(path) or path
    )

    def text_system(det, rec, cls, dictionary, **kwargs):
        assert (det, rec, cls, dictionary) == ("a.onnx", "b.onnx", "c.onnx", "chars.txt")
        return SimpleNamespace(detect_and_ocr=lambda _, **kwargs: [])

    monkeypatch.setattr(ppocr_module, "TextSystem", text_system)
    model = ezonnx.PPOCR(
        det_onnx_path="a.onnx",
        rec_onnx_path="b.onnx",
        cls_onnx_path="c.onnx",
        dict_path="chars.txt",
    )
    result = model(input=np.zeros((5, 8, 3), np.uint8))
    assert loaded == ["a.onnx", "b.onnx", "c.onnx"]
    assert isinstance(result, ezonnx.OCRResult)
    assert result.boxes.shape == (0, 4, 2)
    assert result.scores.shape == (0,)


def test_siglip_accepts_a_full_local_bundle_and_a_single_text(monkeypatch):
    def compile_model(_, path, **kwargs):
        if path == "local-vision.onnx":
            return SimpleNamespace(
                get_inputs=lambda: [SimpleNamespace(name="pixels", shape=(1, 3, 32, 32))],
                run=lambda _, feed: [
                    np.arange(16, dtype=np.float32).reshape(1, 4, 4),
                    np.array([[1, 0]], dtype=np.float32),
                ],
            )
        return SimpleNamespace(
            get_inputs=lambda: [SimpleNamespace(name="input_ids")],
            run=lambda _, feed: [np.zeros((1, 64, 2)), np.array([[1, 0]], dtype=np.float32)],
        )

    def tokenizer(path, **kwargs):
        assert path == "local-tokenizer"
        assert kwargs == {"local_files_only": True}

        def tokenize(texts, **kwargs):
            assert texts == ["cat"]
            return {"input_ids": np.zeros((1, 64), np.int64)}

        return tokenize

    monkeypatch.setattr(ezonnx.SigLIP2, "_compile_from_path", compile_model)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", tokenizer)
    model = ezonnx.SigLIP2(
        vision_onnx_path="local-vision.onnx",
        text_onnx_path="local-text.onnx",
        tokenizer_path="local-tokenizer",
    )
    result = model(input=np.zeros((5, 8, 3), np.uint8), texts="cat")
    assert isinstance(result, ezonnx.FeatureExtractionResult)
    assert (result.label, result.class_id, result.score) == ("cat", 0, 1.0)
    assert result.visualized_img.shape == (5, 8, 3)


def test_yolo_nms_keeps_labels_aligned_with_surviving_boxes(monkeypatch):
    predictions = np.array(
        [
            [16, 16, 10, 10, 0.9, 0.1],
            [16, 16, 10, 10, 0.1, 0.8],
            [28, 28, 4, 4, 0.1, 0.7],
        ],
        dtype=np.float32,
    )

    def run(_, feed):
        assert feed["in"].shape == (1, 3, 32, 48)
        return [predictions.T[None]]

    session = SimpleNamespace(
        get_inputs=lambda: [SimpleNamespace(name="in", shape=(1, 3, 32, 48))],
        run=run,
    )
    monkeypatch.setattr(ezonnx.YOLO, "_compile_from_path", lambda *a, **kw: session)
    model = ezonnx.YOLO(onnx_path="export.onnx")
    result = model(input=np.zeros((16, 20, 3), np.uint8))
    np.testing.assert_array_equal(result.labels, [0, 1])
    np.testing.assert_allclose(result.scores, [0.9, 0.7])
    assert result.boxes.shape == (2, 4)


@pytest.mark.parametrize("model_cls", [ezonnx.YOLOSeg, ezonnx.YOLO26Seg])
def test_segmentation_keeps_mask_and_box_shapes_when_detections_are_empty(monkeypatch, model_cls):
    predictions = (
        np.zeros((1, 7, 1), dtype=np.float32)
        if model_cls is ezonnx.YOLOSeg
        else np.zeros((1, 0, 7), dtype=np.float32)
    )
    session = SimpleNamespace(
        get_inputs=lambda: [SimpleNamespace(name="in", shape=(1, 3, 32, 32))],
        run=lambda *_: [predictions, np.zeros((1, 1, 8, 8), dtype=np.float32)],
    )
    monkeypatch.setattr(model_cls, "_compile_from_path", lambda *a, **kw: session)
    result = model_cls(onnx_path="export.onnx")(np.zeros((5, 8, 3), np.uint8))
    assert isinstance(result, ezonnx.ObjectDetectionResult)
    assert result.boxes.shape == (0, 4)
    assert result.masks.shape == (0, 5, 8) and result.masks.dtype == bool
