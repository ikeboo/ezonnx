"""OpenOCRv2 detection and CTC/AR recognition using ONNX Runtime."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from types import EllipsisType

import cv2
import numpy as np
from PIL import Image

from ezonnx.core.downloader import get_weights
from ezonnx.core.inferencer import Inferencer
from ezonnx.data_classes.ocr import BoxedResult, OCRResult
from ezonnx.models.ppocr.pponnxcr.predict_system import perspective_crop
from ezonnx.ops.preprocess import image_from_path

_REPO_ID = "bukuroo/OpenOCRv2-ONNX"
DEFAULT_COVERAGE_THRESHOLD = 0.70
DET_ALIGNMENT = 32
DET_STRIDE = 4
DET_MEAN = np.asarray([123.675, 116.28, 103.53], dtype=np.float32)
DET_STD = np.asarray([58.395, 57.12, 57.375], dtype=np.float32)
REC_SIZES = [(64, 64), (96, 48), (112, 40), (128, 32)]


def _recognition_input(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    ratio = min(20, max(1, round(width / height)))
    size = REC_SIZES[ratio - 1] if ratio <= 4 else (32 * ratio, 32)
    rgb = Image.fromarray(image[:, :, ::-1]).resize(size, Image.Resampling.BICUBIC)
    data = np.asarray(rgb, dtype=np.float32).transpose(2, 0, 1)
    return np.ascontiguousarray((data[None] / 255 - 0.5) / 0.5)


def _validate_det_size(size: int | None) -> None:
    if size is not None and (not isinstance(size, int) or size <= 0 or size % DET_ALIGNMENT != 0):
        raise ValueError(f"det_size must be None or a positive multiple of {DET_ALIGNMENT}")


def _detection_input(
    image: np.ndarray, size: int | None = None, *, fixed_shape: tuple[int, int] | None = None
) -> tuple[np.ndarray, tuple[float, float], tuple[int, int]]:
    """Fit the image proportionally, then pad the bottom and right edges."""
    _validate_det_size(size)
    h, w = image.shape[:2]
    long_edge = max(h, w)
    target = min(long_edge, 1600) if size is None else size
    factor = target / long_edge
    if fixed_shape is not None:
        factor = min(factor, fixed_shape[0] / h, fixed_shape[1] / w)
    rw, rh = max(1, round(w * factor)), max(1, round(h * factor))
    rgb = Image.fromarray(image[:, :, ::-1])
    if (rw, rh) != (w, h):
        rgb = rgb.resize((rw, rh), Image.Resampling.BILINEAR)

    def align(length: int) -> int:
        return length + (-length % DET_ALIGNMENT)

    canvas_h, canvas_w = fixed_shape or (align(rh), align(rw))
    tensor = np.zeros((1, 3, canvas_h, canvas_w), np.float32)
    tensor[0, :, :rh, :rw] = (
        np.asarray(rgb, dtype=np.float32).transpose(2, 0, 1) - DET_MEAN[:, None, None]
    ) / DET_STD[:, None, None]
    return tensor, (rw / w, rh / h), (rh, rw)


def _decode_detection(
    outputs,
    image_shape,
    scale,
    content_shape,
    iou_threshold,
    score_threshold,
    coverage_threshold=DEFAULT_COVERAGE_THRESHOLD,
):
    dense, sparse, coefficients, basis = outputs

    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -80, 80)))

    confidence = (sigmoid(dense) * sigmoid(sparse))[0, 0]
    rh, rw = content_shape
    confidence[(rh + DET_STRIDE - 1) // DET_STRIDE :, :] = 0
    confidence[:, (rw + DET_STRIDE - 1) // DET_STRIDE :] = 0
    ys, xs = np.nonzero(confidence > score_threshold)
    order = np.argsort(-confidence[ys, xs], kind="stable")[:2000]
    ys, xs = ys[order], xs[order]
    if not len(xs):
        return []
    polygons = (coefficients[0][:, ys, xs].T @ basis).reshape(len(xs), -1, 2)
    polygons += np.stack([xs, ys], axis=-1)[:, None, :]
    polygons *= DET_STRIDE
    h, w = image_shape
    boxes, scores = [], []
    for points, score in zip(polygons, confidence[ys, xs]):
        if not np.isfinite(points).all() or np.min(np.ptp(points, axis=0)) < 4:
            continue
        points /= scale
        points = np.clip(points, (0, 0), (w - 1, h - 1)).astype(np.float32)
        rect = cv2.minAreaRect(points)
        if min(rect[1]) < 2:
            continue
        corners = cv2.boxPoints(rect)
        corners = corners[np.argsort(corners[:, 0], kind="stable")]
        left = corners[:2][np.argsort(corners[:2, 1], kind="stable")]
        right = corners[2:][np.argsort(corners[2:, 1], kind="stable")]
        quad = np.clip([left[0], right[0], right[1], left[1]], (0, 0), (w - 1, h - 1))
        rounded = np.rint(quad).astype(np.int32)
        if cv2.contourArea(rounded) > 0:
            boxes.append(rounded)
            scores.append(float(score))
    keep = _keep_box_indices(boxes, scores, iou_threshold, coverage_threshold)
    keep.sort(key=lambda i: (boxes[i][0, 1], boxes[i][0, 0]))
    return [boxes[i].astype(np.float32) for i in keep]


def _keep_box_indices(
    boxes: Sequence[np.ndarray],
    scores: Sequence[float],
    threshold: float,
    coverage_threshold: float | None = DEFAULT_COVERAGE_THRESHOLD,
) -> list[int]:
    """Suppress duplicates in descending detector confidence order."""
    if not 0 < threshold <= 1 or len(boxes) != len(scores):
        raise ValueError("invalid OCR NMS inputs")
    hulls = [cv2.convexHull(np.asarray(box, np.float32)) for box in boxes]
    areas = [cv2.contourArea(hull) for hull in hulls]
    kept: list[int] = []
    for i in sorted(range(len(boxes)), key=lambda idx: -scores[idx]):
        if areas[i] <= 0:
            continue
        for j in kept:
            intersection, _ = cv2.intersectConvexConvex(hulls[i], hulls[j])
            union = areas[i] + areas[j] - intersection
            if union > 0 and intersection / union >= threshold:
                break
            # A word inside a full line can have very low IoU. Measure coverage
            # of the candidate only, so a small word cannot erase a whole line.
            if coverage_threshold is not None and intersection / areas[i] >= coverage_threshold:
                break
        else:
            kept.append(i)
    return kept


def _decode_ctc(probabilities: np.ndarray, vocab: list[str]) -> tuple[str, float]:
    row = probabilities[0]
    if row.ndim != 2 or row.shape[1] != len(vocab):
        raise ValueError("OpenOCRv2 CTC output does not match its vocabulary")
    ids = row.argmax(axis=1)
    selected = (ids != 0) & (ids != np.concatenate(([0], ids[:-1])))
    if not selected.any():
        return "", 0.0
    scores = row[np.arange(len(ids)), ids]
    return "".join(vocab[i] for i in ids[selected]), float(scores[selected].mean())


class OpenOCRv2(Inferencer):
    """Multilingual scene OCR with shared text detection and CTC or AR recognition.

    Use ``OpenOCRv2()`` for CTC or ``OpenOCRv2("ar")`` for autoregressive decoding.
    By default, detection preserves the input resolution up to a long edge of
    1600 pixels and pads both dimensions to multiples of 32. Set ``det_size``
    to a positive multiple of 32 to resize the long edge explicitly.
    Fixed-shape detectors also constrain the image to their input canvas.

    A higher-scoring detection suppresses a candidate if their IoU reaches
    ``iou_threshold`` or it covers at least ``coverage_threshold`` of the candidate.
    Set ``coverage_threshold=None`` for IoU-only suppression.
    """

    def __init__(
        self,
        identifier: str | None = None,
        *,
        det_onnx_path: str | Path | None = None,
        rec_onnx_path: str | Path | None = None,
        encoder_onnx_path: str | Path | None = None,
        decoder_onnx_path: str | Path | None = None,
        dict_path: str | Path | None = None,
        det_size: int | None = None,
        conf_thresh: float = 0.5,
        det_conf_thresh: float = 0.20,
        iou_threshold: float = 0.30,
        coverage_threshold: float | None = DEFAULT_COVERAGE_THRESHOLD,
        max_text_length: int = 200,
        device: str = "cpu",
        cuda: bool | None = None,
    ) -> None:
        self.identifier = "ctc" if identifier is None else identifier
        self._check_identifier(self.identifier, ("ctc", "ar"))
        _validate_det_size(det_size)
        if (
            not isinstance(max_text_length, int)
            or isinstance(max_text_length, bool)
            or not 1 <= max_text_length <= 200
        ):
            raise ValueError("max_text_length must be an integer from 1 to 200")
        if not (0 <= conf_thresh <= 1 and 0 <= det_conf_thresh <= 1 and 0 < iou_threshold <= 1):
            raise ValueError("invalid OpenOCRv2 confidence or IoU threshold")
        if coverage_threshold is not None and not 0 < coverage_threshold <= 1:
            raise ValueError("coverage_threshold must be None or in (0, 1]")
        if self.identifier == "ctc" and (
            encoder_onnx_path is not None or decoder_onnx_path is not None
        ):
            raise ValueError("encoder_onnx_path and decoder_onnx_path require identifier='ar'")
        if self.identifier == "ar" and rec_onnx_path is not None:
            raise ValueError("use encoder_onnx_path and decoder_onnx_path for AR")

        self.det_size = det_size
        self.conf_thresh = conf_thresh
        self.det_conf_thresh = det_conf_thresh
        self.iou_threshold = iou_threshold
        self.coverage_threshold = coverage_threshold
        self.max_text_length = max_text_length

        def load(role, path, filename):
            options = {"device": device, "cuda": cuda, "submodel_name": role}
            if path is not None:
                return self._compile_from_path(path, **options)
            # Reuse the existing published bundle; Lipla also consumes these filenames.
            return self._download_and_compile(_REPO_ID, filename, **options)

        self.sess_det = load("det", det_onnx_path, "openocrv2_det_dynamic.onnx")
        det_input = self.sess_det.get_inputs()[0]
        self._det_input_name = det_input.name
        height, width = det_input.shape[-2:]
        if isinstance(height, int) != isinstance(width, int):
            raise ValueError("both detector spatial axes must be fixed or both dynamic")
        self._fixed_shape = (height, width) if isinstance(height, int) else None

        if self.identifier == "ctc":
            self.sess_rec = load("rec", rec_onnx_path, "openocrv2_rec_ctc.onnx")
        else:
            self.sess_rec = load("encoder", encoder_onnx_path, "openocrv2_rec_ar_encoder.onnx")
            self.sess_decoder = load("decoder", decoder_onnx_path, "openocrv2_rec_ar_decoder.onnx")
        self._rec_input_name = self.sess_rec.get_inputs()[0].name
        if dict_path is None:
            dict_path = get_weights(_REPO_ID, f"openocrv2_{self.identifier}_characters.json")
        self._vocab = json.loads(Path(dict_path).read_text(encoding="utf-8"))
        if (
            not isinstance(self._vocab, list)
            or len(self._vocab) < 4
            or not all(isinstance(x, str) for x in self._vocab)
        ):
            raise ValueError("OpenOCRv2 dictionary must be a JSON list of token strings")

    def __call__(
        self, input: str | Path | np.ndarray, *, det_size: int | None | EllipsisType = ...
    ) -> OCRResult:
        """Override the detector long edge for this call only.

        Omit ``det_size`` to use the constructor setting, or pass ``None`` for automatic sizing.
        """
        size = self.det_size if det_size is ... else det_size
        image = self._preprocess(input)
        tensor, scale, content = _detection_input(image, size, fixed_shape=self._fixed_shape)
        output = self.sess_det.run(None, {self._det_input_name: tensor})
        boxes = _decode_detection(
            output,
            image.shape[:2],
            scale,
            content,
            self.iou_threshold,
            self.det_conf_thresh,
            self.coverage_threshold,
        )
        regions = []
        for box in boxes:
            crop = perspective_crop(image, box)
            if crop.shape[0] >= 1.5 * crop.shape[1]:
                crop = np.ascontiguousarray(np.rot90(crop))
            if min(crop.shape[:2]) < 2:
                continue
            text, score = self._recognize(crop)
            if text.strip() and score >= self.conf_thresh:
                regions.append(BoxedResult(box=box, img=crop, text=text, score=score))
        return self._postprocess(regions, original_img=image)

    def _preprocess(self, input: str | Path | np.ndarray) -> np.ndarray:
        image = image_from_path(input)
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("OpenOCRv2 expects a uint8 BGR image of shape (H, W, 3)")
        return image

    def _postprocess(self, output: list[BoxedResult], *, original_img: np.ndarray) -> OCRResult:
        return OCRResult(
            original_img=original_img,
            boxes=np.asarray([region.box for region in output], dtype=np.float32).reshape(-1, 4, 2),
            texts=[region.text for region in output],
            scores=np.asarray([region.score for region in output], dtype=np.float32),
            crops=[region.img for region in output],
        )

    def _recognize(self, crop: np.ndarray) -> tuple[str, float]:
        features = self.sess_rec.run(None, {self._rec_input_name: _recognition_input(crop)})[0]
        if self.identifier == "ctc":
            return _decode_ctc(features, self._vocab)
        return self._decode_ar(features)

    def _decode_ar(self, memory: np.ndarray) -> tuple[str, float]:
        inputs = self.sess_decoder.get_inputs()
        caches = [
            np.zeros((1, spec.shape[1], 0, spec.shape[3]), dtype=np.float32) for spec in inputs[2:]
        ]
        token = len(self._vocab) - 2  # BOS
        chars, scores = [], []
        for _ in range(self.max_text_length):
            args = [np.array([[token]], dtype=np.int64), memory, *caches]
            probs, *caches = self.sess_decoder.run(
                None, {spec.name: arg for spec, arg in zip(inputs, args, strict=True)}
            )
            if probs.shape != (1, len(self._vocab) - 2):
                raise ValueError("OpenOCRv2 AR output does not match its vocabulary")
            token = int(probs[0].argmax())
            if token == 0:  # EOS; repeated non-EOS tokens are meaningful in AR.
                break
            chars.append(self._vocab[token])
            scores.append(float(probs[0, token]))
        return "".join(chars), float(np.mean(scores)) if scores else 0.0
