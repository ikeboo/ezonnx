import cv2
import numpy as np

from .result import ImageResult


class GazeResult(ImageResult):
    """One row per face in the original image.

    boxes: (N, 4) XYXY pixel coordinates, scores: (N,) YuNet scores.
    eye_centers: (N, 2, 2) pixel coordinates in OMZ left/right input order.
    eye_open_scores: (N, 2) eye-state probabilities in the same order.
    head_pose_deg: (N, 3) head yaw, pitch, roll in degrees (Open Model Zoo convention).
    gaze_vectors: (N, 3) unit rays, x right, y up, z toward the camera.
    gaze_angles_deg: (N, 2) horizontal (right positive) and vertical (up positive).
    camera_angle_deg: (N,) angular distance from the eye-to-camera line.
    valid: (N,) whether gaze was estimated; invalid gaze fields are NaN.
    looking_at_camera: (N,) thresholded heuristic, always False for invalid gaze.
    """

    boxes: np.ndarray
    scores: np.ndarray
    eye_centers: np.ndarray
    eye_open_scores: np.ndarray
    head_pose_deg: np.ndarray
    gaze_vectors: np.ndarray
    gaze_angles_deg: np.ndarray
    camera_angle_deg: np.ndarray
    valid: np.ndarray
    looking_at_camera: np.ndarray

    def _visualize(self) -> np.ndarray:
        image = self.original_img.copy()
        short_side = min(image.shape[:2])
        line_width = max(2, short_side // 300)
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = max(0.45, short_side / 480)
        text_thickness = max(1, line_width // 2)
        for i, box in enumerate(self.boxes):
            x1, y1, x2, y2 = np.rint(box).astype(int)
            color = (50, 210, 70) if self.looking_at_camera[i] else (30, 175, 255)
            if not self.valid[i]:
                color = (150, 150, 150)
            cv2.rectangle(image, (x1, y1), (x2, y2), color, line_width)
            if not self.valid[i]:
                continue
            label = f"{self.camera_angle_deg[i]:.1f} deg"
            (text_width, text_height), _ = cv2.getTextSize(label, font, font_scale, text_thickness)
            label_x = min(x1, max(0, image.shape[1] - text_width))
            label_y = max(text_height, y1 - 2 * line_width)
            cv2.putText(
                image,
                label,
                (label_x, label_y),
                font,
                font_scale,
                color,
                text_thickness,
                cv2.LINE_AA,
            )
            direction = self.gaze_vectors[i, :2] * np.array([1, -1])
            arrow_length = max(7.5 * line_width, 0.45 * (x2 - x1))
            for eye in self.eye_centers[i]:
                start = tuple(np.rint(eye).astype(int))
                end = tuple(np.rint(eye + direction * arrow_length).astype(int))
                cv2.circle(image, start, line_width, color, -1, cv2.LINE_AA)
                if start != end:
                    cv2.arrowedLine(
                        image, start, end, color, line_width, cv2.LINE_AA, tipLength=0.25
                    )
        return image
