import cv2
import numpy as np

from .result import ImageResult, Result


class BoxedResult(Result):
    """One text region produced by the OCR pipeline."""

    box: np.ndarray
    img: np.ndarray
    text: str
    score: float


class OCRResult(ImageResult):
    """Recognized texts, quadrilateral boxes, and confidence scores in reading order."""

    boxes: np.ndarray
    texts: list[str]
    scores: np.ndarray
    crops: list[np.ndarray]

    def _visualize(self) -> np.ndarray:
        image = np.full(self.original_img.shape, 255, dtype=np.uint8)
        for box, text in zip(self.boxes, self.texts):
            points = np.rint(box).astype(np.int32)
            cv2.polylines(image, [points], True, (0, 255, 0), 2)
            base_width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)[0][0]
            if base_width > 0:
                scale = max(1, np.linalg.norm(box[0] - box[1])) / base_width
                text_height = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)[0][1]
                x = int(points[:, 0].min())
                y = int((points[:, 1].min() + points[:, 1].max() + text_height) // 2)
                cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (45, 45, 45), 2)
        return image
