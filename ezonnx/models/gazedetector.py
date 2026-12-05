from math import atan2, cos, degrees, hypot, radians, sin

import cv2
import numpy as np
import onnxruntime as ort

from ..core.downloader import get_weights
from ..core.inferencer import Inferencer
from ..data_classes.gaze import GazeResult
from ..ops.preprocess import image_from_path
from ._pinto_gaze import get_pinto_gaze_weights, pinto_gaze_vector, preprocess_pinto_gaze
from ._qualcomm_eyegaze import eye_vector, get_qualcomm_eyegaze_weights, preprocess_eye
from .yunet import YuNet

HF_REPO_ID = "bukuroo/GazeDetector-ONNX"
HF_FILENAMES = {
    role: f"gazedetector_default_{role}.onnx"
    for role in ("gaze", "head-pose", "landmarks", "eye-state")
}
_POSE_OUTPUTS = ["angle_y_fc", "angle_p_fc", "angle_r_fc"]
# OMZ demo and its open/closed example crops agree: index 1 means open
# for the published ONNX, despite the model README listing the labels reversed.
_OPEN_CLASS = 1
# The released graph/demo represent a frontal gaze as -Z. Expose +Z toward camera.
_CAMERA_Z_SIGN = -1


class GazeDetector(Inferencer):
    """Multi-face gaze estimation with YuNet and shared Open Model Zoo face models.

    Select the gaze model with `identifier`: `"default"` uses Open Model Zoo
    ADAS; `"qualcomm-eyegaze"` uses Qualcomm EyeGaze FP32; `"pinto"` uses the
    screen-eye-tracking gaze graph (without screen projection or calibration).
    An original local Qualcomm ONNX requires `eyegaze.data` next to the graph.

    `camera_angle_threshold_deg` is an angular tolerance, not a model confidence.
    Calibrate it for the camera and subjects. `face_onnx_path` and the four
    role-specific paths allow fully offline inference.
    """

    def __init__(
        self,
        identifier: str | None = None,
        *,
        gaze_onnx_path: str | None = None,
        head_pose_onnx_path: str | None = None,
        landmarks_onnx_path: str | None = None,
        eye_state_onnx_path: str | None = None,
        face_onnx_path: str | None = None,
        face_size: int = 320,
        face_conf_thresh: float = 0.5,
        camera_angle_threshold_deg: float = 15.0,
        device: str = "cpu",
        cuda: bool | None = None,
    ) -> None:
        self.identifier = "default" if identifier is None else identifier
        if any(
            path is None
            for path in (
                gaze_onnx_path,
                head_pose_onnx_path,
                landmarks_onnx_path,
                eye_state_onnx_path,
            )
        ):
            self._check_identifier(self.identifier, ("default", "qualcomm-eyegaze", "pinto"))
        if not 0 <= camera_angle_threshold_deg <= 90:
            raise ValueError("camera_angle_threshold_deg must be in [0, 90].")
        if not isinstance(face_size, int) or face_size < 32 or face_size % 32:
            raise ValueError("face_size must be a positive integer multiple of 32.")
        self.camera_angle_threshold_deg = camera_angle_threshold_deg
        self.face_detector = YuNet(
            size=face_size, conf_thresh=face_conf_thresh, onnx_path=face_onnx_path, device=device
        )

        def make_session_options() -> ort.SessionOptions:
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            return options

        def load(role: str, path: str | None):
            path = path if path is not None else get_weights(HF_REPO_ID, HF_FILENAMES[role])
            return self._compile_from_path(
                path,
                device=device,
                cuda=cuda,
                make_session_options=make_session_options,
                submodel_name=role,
            )

        if gaze_onnx_path is None:
            if self.identifier == "qualcomm-eyegaze":
                gaze_onnx_path = get_qualcomm_eyegaze_weights()
            elif self.identifier == "pinto":
                gaze_onnx_path = get_pinto_gaze_weights()
        self.gaze_model = load("gaze", gaze_onnx_path)
        self.head_pose_model = load("head-pose", head_pose_onnx_path)
        self.landmarks_model = load("landmarks", landmarks_onnx_path)
        self.eye_state_model = load("eye-state", eye_state_onnx_path)
        self.head_input = self.head_pose_model.get_inputs()[0].name
        self.landmark_input = self.landmarks_model.get_inputs()[0].name
        self.eye_input = self.eye_state_model.get_inputs()[0].name

    @staticmethod
    def _preprocess(
        input: str | np.ndarray, *, size: int = 60, eye_state: bool = False
    ) -> np.ndarray:
        image = image_from_path(input)
        # Area resampling averages the crop when shrinking to the model's input size.
        interpolation = cv2.INTER_AREA if image.shape[0] > size else cv2.INTER_CUBIC
        resized = cv2.resize(image, (size, size), interpolation=interpolation)
        tensor = resized.transpose(2, 0, 1)[None].astype(np.float32, order="C")
        if eye_state:
            tensor -= 127.0
            tensor /= 255.0
        return tensor

    @staticmethod
    def _square(image: np.ndarray, center: np.ndarray, side: int) -> np.ndarray | None:
        h, w = image.shape[:2]
        if side < 2 or not (0 <= center[0] < w and 0 <= center[1] < h):
            return None
        return cv2.getRectSubPix(image, (side, side), (float(center[0]), float(center[1])))

    @staticmethod
    def _rotate(image: np.ndarray, roll: float) -> np.ndarray:
        h, w = image.shape[:2]
        rot = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), roll, 1)
        return cv2.warpAffine(image, rot, (w, h), borderMode=cv2.BORDER_REPLICATE)

    @staticmethod
    def _decode_gaze(
        output: np.ndarray, roll: float
    ) -> tuple[np.ndarray, np.ndarray, float] | None:
        vector = np.asarray(output, dtype=np.float32).reshape(3).copy()
        vector[2] *= _CAMERA_Z_SIGN
        return GazeDetector._camera_result(vector, roll)

    @staticmethod
    def _camera_result(vector: np.ndarray, roll: float) -> tuple[np.ndarray, np.ndarray, float] | None:
        magnitude = float(np.linalg.norm(vector))
        if not np.isfinite(magnitude) or magnitude <= 1e-12:
            return None
        vector = vector / magnitude
        x, y, z = vector
        c, s = cos(radians(roll)), sin(radians(roll))
        vector = np.array([x * c + y * s, -x * s + y * c, z], np.float32)
        x, y, z = vector
        angles = np.array([degrees(atan2(x, z)), degrees(atan2(y, hypot(x, z)))], dtype=np.float32)
        return vector, angles, degrees(atan2(hypot(x, y), z))

    def __call__(self, input: str | np.ndarray) -> GazeResult:
        image = image_from_path(input)
        if image.ndim != 3 or image.shape[2] != 3 or not image.size or image.dtype != np.uint8:
            raise ValueError("Expected a non-empty uint8 BGR image with shape (H, W, 3).")
        faces = self.face_detector(image)
        count = len(faces.boxes)
        h, w = image.shape[:2]
        boxes = np.clip(faces.boxes, 0, [w - 1, h - 1, w - 1, h - 1]).astype(np.float32)

        def missing(*shape: int) -> np.ndarray:
            return np.full((count, *shape), np.nan, dtype=np.float32)

        result = GazeResult(
            original_img=image,
            boxes=boxes,
            scores=faces.scores,
            eye_centers=missing(2, 2),
            eye_open_scores=missing(2),
            head_pose_deg=missing(3),
            gaze_vectors=missing(3),
            gaze_angles_deg=missing(2),
            camera_angle_deg=missing(),
            valid=np.zeros(count, dtype=bool),
            looking_at_camera=np.zeros(count, dtype=bool),
        )
        predictions = []
        for i, ((x1, y1, x2, y2), original_box) in enumerate(zip(boxes, faces.boxes)):
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            face_w, face_h = original_box[2:] - original_box[:2]
            side = int(round(min(max(1.15 * face_w, 1.13 * face_h), max(h, w))))
            center = (original_box[:2] + original_box[2:]) / 2
            center[1] += 0.037 * face_h
            face = self._square(image, center, side)
            if face is None:
                continue
            face_tensor = self._preprocess(face)
            pose = np.array(
                [
                    np.asarray(angle).item()
                    for angle in self.head_pose_model.run(
                        _POSE_OUTPUTS, {self.head_input: face_tensor}
                    )
                ],
                np.float32,
            )
            result.head_pose_deg[i] = pose
            if not np.isfinite(pose).all():
                continue
            marks = self.landmarks_model.run(None, {self.landmark_input: face_tensor})[0]
            marks = np.asarray(marks).reshape(35, 2)[:4] * side + center - (side - 1) / 2
            eye_images: list[np.ndarray | None] = []
            for j, (a, b) in enumerate(marks.reshape(2, 2, 2)):
                if not np.isfinite([a, b]).all():
                    eye_images.append(None)
                    continue
                eye_center = (a + b) / 2
                result.eye_centers[i, j] = eye_center
                eye_side = int(round(1.8 * np.linalg.norm(a - b)))
                eye = self._square(image, eye_center, eye_side) if eye_side <= side else None
                if eye is not None:
                    eye = self._rotate(eye, float(pose[2]))
                    state = self.eye_state_model.run(
                        None, {self.eye_input: self._preprocess(eye, size=32, eye_state=True)}
                    )[0]
                    result.eye_open_scores[i, j] = np.asarray(state).reshape(2)[_OPEN_CLASS]
                eye_images.append(eye)
            left, right = eye_images
            if left is None or right is None or not np.all(result.eye_open_scores[i] > 0.5):
                continue
            roll = float(pose[2])
            if self.identifier == "qualcomm-eyegaze":
                vector = self._estimate_qualcomm(left, right)
            elif self.identifier == "pinto":
                tensor = preprocess_pinto_gaze(image, result.eye_centers[i], float(face_w))
                (mesh,) = self.gaze_model.run(["output"], {"input": tensor})
                vector = pinto_gaze_vector(mesh)
                roll = 0.0
            else:
                aligned_pose = pose[None].copy()
                aligned_pose[0, 2] = 0
                (vector,) = self.gaze_model.run(
                    None,
                    {
                        "left_eye_image": self._preprocess(left),
                        "right_eye_image": self._preprocess(right),
                        "head_pose_angles": aligned_pose,
                    },
                )
            if vector is not None:
                predictions.append((i, vector, roll))
        return self._postprocess(predictions, result=result)

    def _postprocess(
        self, output: list[tuple[int, np.ndarray, float]], *, result: GazeResult
    ) -> GazeResult:
        for i, vector, roll in output:
            if self.identifier in ("qualcomm-eyegaze", "pinto"):
                gaze = self._camera_result(vector, roll)
            else:
                gaze = self._decode_gaze(vector, roll)
            if gaze is not None:
                vector, angles, camera_angle = gaze
                result.gaze_vectors[i] = vector
                result.gaze_angles_deg[i] = angles
                result.camera_angle_deg[i] = camera_angle
                result.valid[i] = True
                result.looking_at_camera[i] = camera_angle <= self.camera_angle_threshold_deg
        return result

    def _estimate_qualcomm(
        self, left: np.ndarray, right: np.ndarray
    ) -> np.ndarray | None:
        vectors = []
        for eye, right_eye in ((left, False), (right, True)):
            (output,) = self.gaze_model.run(
                ["gaze_pitchyaw"], {"image": preprocess_eye(eye, right_eye=right_eye)}
            )
            if not np.isfinite(output).all():
                return None
            vectors.append(eye_vector(output, right_eye=right_eye))
        return np.mean(vectors, axis=0)
