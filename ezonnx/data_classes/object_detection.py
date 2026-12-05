import cv2
import numpy as np
from .result import ImageResult

from ..ops.postprocess import draw_boxes, COLORS


class ObjectDetectionResult(ImageResult):
    """Bounding boxes in original-image xyxy coordinates, class IDs, and scores."""

    boxes: np.ndarray
    labels: np.ndarray
    scores: np.ndarray

    def _visualize(self) -> np.ndarray:
        return draw_boxes(self.original_img, self.boxes, self.labels, self.scores, draw_labels=True)


class OBBResult(ObjectDetectionResult):
    """Oriented boxes as four (x, y) corners per row and angles in radians."""

    angles: np.ndarray

    def _visualize(self) -> np.ndarray:
        img = self.original_img.copy()
        line_width = max(2, int(min(img.shape[:2]) / 300))
        for box, label in zip(self.boxes, self.labels):
            color = tuple(COLORS[label % len(COLORS)])
            pts = box.reshape(-1, 2).astype(np.int32)
            cv2.polylines(img, [pts], isClosed=True, color=color, thickness=line_width)
        return img


class InstanceSegmentationResult(ObjectDetectionResult):
    """Detected objects with boolean masks of shape (N, H, W)."""

    masks: np.ndarray

    @classmethod
    def empty(cls, original_img: np.ndarray) -> "InstanceSegmentationResult":
        return cls(
            original_img=original_img,
            boxes=np.empty((0, 4), dtype=np.float32),
            labels=np.empty(0, dtype=np.int64),
            scores=np.empty(0, dtype=np.float32),
            masks=np.empty((0, *original_img.shape[:2]), dtype=bool),
        )

    def _visualize(self) -> np.ndarray:
        img = self.original_img.copy()
        for mask, label in zip(self.masks, self.labels):
            color = COLORS[label % len(COLORS)]
            img[mask] = (img[mask] * 0.5 + color * 0.5).astype(np.uint8)
        return draw_boxes(img, self.boxes, self.labels, self.scores)


class PoseDetectionResult(ImageResult):
    """Detected poses and any per-keypoint confidence scores.

    Keypoints have shape (N, K, 2) or (N, K, 3). The threshold controls which
    keypoints are drawn. Scores are absent for models that only score the box.
    """

    boxes: np.ndarray
    scores: np.ndarray
    keypoints: np.ndarray
    keypoint_scores: np.ndarray | None = None
    keypoint_thresh: float = 0.3

    def _visualize(self) -> np.ndarray:
        """Visualize the keypoints and skeleton on image.

        Returns:
            img (np.ndarray): Visualized image.
        """
        img = self.original_img.copy()
        line_width = max(2, int(min(img.shape[0], img.shape[1]) / 300))
        keypoints = self.keypoints
        scores = self.keypoint_scores
        if scores is None:
            scores = np.ones(keypoints.shape[:2], dtype=np.float32)
        thr = self.keypoint_thresh
        # default color
        n_keypoints = keypoints.shape[-2]
        if n_keypoints == 17:
            start_id = 0
            end_id = 19
        elif n_keypoints == 133:
            start_id = 0
            end_id = 65
        elif n_keypoints == 21:
            start_id = 25
            end_id = 45
        else:
            start_id = 0
            end_id = 0

        skeleton = [
            (15, 13),
            (13, 11),
            (16, 14),
            (14, 12),
            (11, 12),
            (5, 11),
            (6, 12),
            (5, 6),
            (5, 7),
            (6, 8),
            (7, 9),
            (8, 10),
            (1, 2),
            (0, 1),
            (0, 2),
            (1, 3),
            (2, 4),
            (3, 5),
            (4, 6),
            (15, 17),
            (15, 18),
            (15, 19),
            (16, 20),
            (16, 21),
            (16, 22),
            (91, 92),
            (92, 93),
            (93, 94),
            (94, 95),
            (91, 96),
            (96, 97),
            (97, 98),
            (98, 99),
            (91, 100),
            (100, 101),
            (101, 102),
            (102, 103),
            (91, 104),
            (104, 105),
            (105, 106),
            (106, 107),
            (91, 108),
            (108, 109),
            (109, 110),
            (110, 111),
            (112, 113),
            (113, 114),
            (114, 115),
            (115, 116),
            (112, 117),
            (117, 118),
            (118, 119),
            (119, 120),
            (112, 121),
            (121, 122),
            (122, 123),
            (123, 124),
            (112, 125),
            (125, 126),
            (126, 127),
            (127, 128),
            (112, 129),
            (129, 130),
            (130, 131),
            (131, 132),
        ][start_id:end_id]
        if n_keypoints == 21:
            skeleton = np.array(skeleton) - 91

        palette = [
            [51, 153, 255],
            [0, 255, 0],
            [255, 128, 0],
            [255, 255, 255],
            [255, 153, 255],
            [102, 178, 255],
            [255, 51, 51],
        ]
        link_color = [
            1,
            1,
            2,
            2,
            0,
            0,
            0,
            0,
            1,
            2,
            1,
            2,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            1,
            1,
            1,
            2,
            2,
            2,
            2,
            2,
            2,
            2,
            4,
            4,
            4,
            4,
            5,
            5,
            5,
            5,
            6,
            6,
            6,
            6,
            1,
            1,
            1,
            1,
            2,
            2,
            2,
            2,
            4,
            4,
            4,
            4,
            5,
            5,
            5,
            5,
            6,
            6,
            6,
            6,
            1,
            1,
            1,
            1,
        ][start_id:end_id]
        point_color = [
            0,
            0,
            0,
            0,
            0,
            1,
            2,
            1,
            2,
            1,
            2,
            1,
            2,
            1,
            2,
            1,
            2,
            2,
            2,
            2,
            2,
            2,
            2,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            3,
            2,
            2,
            2,
            2,
            4,
            4,
            4,
            4,
            5,
            5,
            5,
            5,
            6,
            6,
            6,
            6,
            1,
            1,
            1,
            1,
            3,
            2,
            2,
            2,
            2,
            4,
            4,
            4,
            4,
            5,
            5,
            5,
            5,
            6,
            6,
            6,
            6,
            1,
            1,
            1,
            1,
        ][:n_keypoints]

        # draw keypoints and skeleton
        for points, score in zip(keypoints, scores):
            points = points[:, :2]  # if 3d pose, ignore z
            for index, (point, confidence) in enumerate(zip(points, score)):
                if confidence >= thr:
                    color = palette[point_color[index]] if index < len(point_color) else palette[0]
                    cv2.circle(
                        img,
                        tuple(point.astype(np.int32)),
                        line_width + 2,
                        color,
                        line_width,
                        cv2.LINE_AA,
                    )
            for (u, v), color in zip(skeleton, link_color):
                if score[u] >= thr and score[v] >= thr:
                    cv2.line(
                        img,
                        tuple(points[u].astype(np.int32)),
                        tuple(points[v].astype(np.int32)),
                        palette[color],
                        line_width,
                        cv2.LINE_AA,
                    )

        img = draw_boxes(
            img, self.boxes, np.zeros((len(self.boxes),), dtype=int), self.scores, draw_labels=False
        )

        return img


class FaceDetectionResult(PoseDetectionResult):
    """Face boxes and five landmarks per face."""

    @property
    def face_imgs(self) -> list[np.ndarray]:
        """Crop each face from the original image."""
        height, width = self.original_img.shape[:2]
        boxes = np.clip(self.boxes, 0, [width, height, width, height]).astype(int)
        return [self.original_img[y1:y2, x1:x2] for x1, y1, x2, y2 in boxes]
