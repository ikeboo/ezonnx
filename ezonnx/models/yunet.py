from pathlib import Path

import cv2
import numpy as np
import onnx

from ..core.downloader import get_weights
from ..core.inferencer import Inferencer
from ..data_classes.object_detection import FaceDetectionResult
from ..ops.postprocess import xlylwh2xyxy
from ..ops.preprocess import image_from_path, letterbox

_STRIDES = (8, 16, 32)
_OUTPUT_NAMES = [
    f"{head}_{stride}" for stride in _STRIDES for head in ("cls", "obj", "bbox", "kps")
]


class YuNet(Inferencer):
    """Face and landmark detection using YuNet."""

    def __init__(
        self,
        identifier: str | None = None,
        *,
        onnx_path: str | Path | None = None,
        quantize: str | None = None,
        size: int = 640,
        conf_thresh: float = 0.3,
        iou_thresh: float = 0.3,
        top_k: int = 500,
        device: str = "cpu",
    ) -> None:
        self._check_device(device)
        if onnx_path is None:
            identifier = "default" if identifier is None else identifier
            self._check_identifier(identifier, ("default",))
            self._check_quantize(quantize, (None, "int8"))
            suffix = f"_{quantize}" if quantize is not None else ""
            onnx_path = get_weights("bukuroo/YuNet-ONNX", f"yunet_{identifier}{suffix}.onnx")
        self.size = size
        self._conf_thresh = conf_thresh
        self._iou_thresh = iou_thresh
        self._top_k = top_k
        self._sess = None
        if device == "webgpu":
            self._padded_size = (size + 31) // 32 * 32
            self._sess = self._try_webgpu_session(lambda: self._model_for_input_size(onnx_path))
        if self._sess is None:
            self._model = cv2.FaceDetectorYN.create(
                str(onnx_path),
                "",
                (size, size),
                score_threshold=conf_thresh,
                top_k=top_k,
                nms_threshold=iou_thresh,
            )
        else:
            self._input_name = self._sess.get_inputs()[0].name

    def __call__(self, input: str | np.ndarray) -> FaceDetectionResult:
        image = image_from_path(input)
        padded, ratio = self._preprocess(image)
        if self._sess is None:
            _, output = self._model.detect(padded)
        else:
            output = self._detect_webgpu(padded)
        return self._postprocess(output, original_img=image, ratio=ratio)

    def _model_for_input_size(self, onnx_path: str | Path) -> str | bytes:
        # FaceDetectorYN accepts different sizes even when the export declares a fixed input.
        model = onnx.load(onnx_path)
        height, width = model.graph.input[0].type.tensor_type.shape.dim[2:]
        if all(dim.dim_value in (0, self._padded_size) for dim in (height, width)):
            return str(onnx_path)
        height.dim_value = width.dim_value = self._padded_size
        for output in model.graph.output:
            if output.name in _OUTPUT_NAMES:
                stride = int(output.name.rsplit("_", 1)[1])
                output.type.tensor_type.shape.dim[1].dim_value = (self._padded_size // stride) ** 2
        # Intermediate shapes in the export describe the original input size.
        del model.graph.value_info[:]
        return model.SerializeToString()

    def _detect_webgpu(self, image: np.ndarray) -> np.ndarray:
        assert self._sess is not None
        padding = self._padded_size - self.size
        image = cv2.copyMakeBorder(image, 0, padding, 0, padding, cv2.BORDER_CONSTANT)
        blob = cv2.dnn.blobFromImage(image)
        output = self._sess.run(_OUTPUT_NAMES, {self._input_name: blob})
        candidates = []
        for index, stride in enumerate(_STRIDES):
            cls, obj, boxes, keypoints = output[index * 4 : index * 4 + 4]
            scores = np.sqrt(np.clip(cls.ravel(), 0, 1) * np.clip(obj.ravel(), 0, 1))
            selected = np.flatnonzero(scores >= self._conf_thresh)
            rows, cols = np.divmod(selected, self._padded_size // stride)
            grid = np.column_stack((cols, rows)).astype(np.float32)
            boxes = boxes.reshape(-1, 4)[selected]
            centers = (boxes[:, :2] + grid) * stride
            sizes = np.exp(boxes[:, 2:]) * stride
            landmarks = (keypoints.reshape(-1, 5, 2)[selected] + grid[:, None]) * stride
            landmarks = landmarks.reshape(-1, 10)
            candidates.append(
                np.column_stack((centers - sizes / 2, sizes, landmarks, scores[selected]))
            )

        faces = np.concatenate(candidates)
        if len(faces) <= 1:
            return faces
        keep = cv2.dnn.NMSBoxes(
            faces[:, :4].astype(int).tolist(), faces[:, 14].tolist(),
            self._conf_thresh, self._iou_thresh, top_k=self._top_k,
        )
        return faces[np.asarray(keep, dtype=int).ravel()]

    def _preprocess(self, input: str | np.ndarray) -> tuple[np.ndarray, float]:
        return letterbox(image_from_path(input), self.size)

    def _postprocess(
        self, output: np.ndarray | None, *, original_img: np.ndarray, ratio: float
    ) -> FaceDetectionResult:
        faces = np.empty((0, 15), np.float32) if output is None else np.asarray(output, np.float32)
        return FaceDetectionResult(
            original_img=original_img,
            boxes=xlylwh2xyxy(faces[:, :4]) / ratio,
            scores=faces[:, 14],
            keypoints=faces[:, 4:14].reshape(-1, 5, 2) / ratio,
            keypoint_thresh=0,
        )
