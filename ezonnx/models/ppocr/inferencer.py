import numpy as np

from ...core.downloader import get_weights
from ...core.inferencer import Inferencer
from ...data_classes.ocr import BoxedResult, OCRResult
from ...ops.preprocess import image_from_path
from .pponnxcr.predict_system import TextSystem


class PPOCR(Inferencer):
    """PaddleOCR text detection, orientation classification, and recognition."""

    def __init__(
        self,
        identifier: str | None = None,
        *,
        det_onnx_path: str | None = None,
        rec_onnx_path: str | None = None,
        cls_onnx_path: str | None = None,
        dict_path: str | None = None,
        conf_thresh: float = 0.5,
        det_conf_thresh: float = 0.6,
        unclip_ratio: float = 1.3,
        device: str = "cpu",
        cuda: bool | None = None,
    ) -> None:
        repo_id = "bukuroo/PPOCR-ONNX"
        identifier = "v5-server" if identifier is None else identifier
        if any(path is None for path in (det_onnx_path, rec_onnx_path, cls_onnx_path, dict_path)):
            self._check_identifier(identifier, ("v5-server", "v5-mobile"))
        version = identifier.split("-")[0]

        def load(role, onnx_path, variant):
            if onnx_path is not None:
                return self._compile_from_path(
                    onnx_path, device=device, cuda=cuda, submodel_name=role
                )
            return self._download_and_compile(
                repo_id,
                f"ppocr_{variant}_{role}.onnx",
                device=device,
                cuda=cuda,
                submodel_name=role,
            )

        self.sess_det = load("det", det_onnx_path, identifier)
        self.sess_rec = load("rec", rec_onnx_path, identifier)
        self.sess_cls = load("cls", cls_onnx_path, version)
        if dict_path is None:
            dict_path = get_weights(repo_id, f"ppocr{version}_dict.txt")
        self.conf_thresh = conf_thresh
        self.text_system = TextSystem(
            self.sess_det,
            self.sess_rec,
            self.sess_cls,
            dict_path,
            use_angle_cls=True,
            box_thresh=det_conf_thresh,
            unclip_ratio=unclip_ratio,
        )

    def __call__(self, input: str | np.ndarray) -> OCRResult:
        image = self._preprocess(input)
        output = self.text_system.detect_and_ocr(image, drop_score=self.conf_thresh)
        return self._postprocess(output, original_img=image)

    def _preprocess(self, input: str | np.ndarray) -> np.ndarray:
        return image_from_path(input)

    def _postprocess(self, output: list[BoxedResult], *, original_img: np.ndarray) -> OCRResult:
        return OCRResult(
            original_img=original_img,
            boxes=np.asarray([region.box for region in output], dtype=np.float32).reshape(-1, 4, 2),
            scores=np.asarray([region.score for region in output], dtype=np.float32),
            texts=[region.text for region in output],
            crops=[region.img for region in output],
        )
