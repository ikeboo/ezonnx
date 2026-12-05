import cv2
import numpy as np
import onnxruntime as ort

from ..core.inferencer import Inferencer
from ..data_classes.motion import MotionResult
from ..ops.postprocess import apply_savgol_filter_to_skeleton
from ..ops.preprocess import coco_h36m
from .rtmpose import RTMPose


class MotionBERT3D(Inferencer):
    """Lift a video or a (T, 17, 2) sequence of COCO keypoints to 3D.

    Both inputs are normalized and converted to H36M joint order before inference.
    """

    def __init__(
        self,
        identifier: str | None = None,
        *,
        onnx_path: str | None = None,
        pose_detector: Inferencer | None = None,
        device: str = "cpu",
        cuda: bool | None = None,
    ) -> None:
        if onnx_path is None:
            identifier = "27" if identifier is None else identifier
            self._check_identifier(identifier, ("27", "81", "243"))
            self.sess = self._download_and_compile(
                "bukuroo/MotionBERT3D-ONNX",
                f"motionbert3d_{identifier}.onnx",
                device=device,
                cuda=cuda,
            )
        else:
            self.sess = self._compile_from_path(onnx_path, device=device, cuda=cuda)

        self.n_frames = self.sess.get_inputs()[0].shape[1]
        if not isinstance(self.n_frames, int) or self.n_frames <= 0:
            raise ValueError("The ONNX model must declare a fixed positive frame count.")
        self._pose_detector = pose_detector
        self._device = device
        self._cuda = cuda

    def __call__(
        self,
        input: str | np.ndarray,
        *,
        stride: int = 5,
        start_frame: int = 0,
        end_frame: int | None = None,
    ) -> MotionResult:
        if not 1 <= stride <= self.n_frames:
            raise ValueError(f"stride must be between 1 and {self.n_frames}.")
        if start_frame < 0 or (end_frame is not None and end_frame <= start_frame):
            raise ValueError("Expected 0 <= start_frame < end_frame.")
        keypoints_2d = self._preprocess(input, start_frame=start_frame, end_frame=end_frame)
        output = pose2d_to_3d(self.sess, keypoints_2d, input_len=self.n_frames, stride=stride)
        return self._postprocess(output, keypoints_2d=keypoints_2d)

    def _preprocess(
        self,
        input: str | np.ndarray,
        *,
        start_frame: int = 0,
        end_frame: int | None = None,
    ) -> np.ndarray:
        if isinstance(input, str):
            keypoints = self._read_video(input, start_frame, end_frame)
        else:
            keypoints = np.asarray(input, dtype=np.float32)
            if keypoints.ndim == 3:
                keypoints = keypoints[start_frame:end_frame]
        if keypoints.ndim != 3 or keypoints.shape[1:] != (17, 2) or not len(keypoints):
            raise ValueError("Expected at least one frame of COCO keypoints with shape (T, 17, 2).")
        normalized = np.empty_like(keypoints)
        previous = np.zeros((17, 2), dtype=np.float32)
        for index, frame in enumerate(keypoints):
            if np.isfinite(frame).all() and np.any(frame):
                previous = normalize_skeleton(frame)
            normalized[index] = previous
        converted, _ = coco_h36m(normalized)
        window = min(25, len(converted))
        window -= (window + 1) % 2
        if window >= 3:
            return apply_savgol_filter_to_skeleton(converted, window_length=window)
        return converted

    def _read_video(self, path: str, start_frame: int, end_frame: int | None) -> np.ndarray:
        if self._pose_detector is None:
            self._pose_detector = RTMPose(device=self._device, cuda=self._cuda)
        capture = cv2.VideoCapture(path)
        try:
            if not capture.isOpened():
                raise ValueError(f"Failed to open video {path!r}.")
            if start_frame:
                capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            poses = []
            previous = np.zeros((17, 2), dtype=np.float32)
            while end_frame is None or start_frame + len(poses) < end_frame:
                ok, frame = capture.read()
                if not ok:
                    break
                result = self._pose_detector(frame)
                if len(result.keypoints):
                    previous = np.asarray(result.keypoints[0], dtype=np.float32)
                poses.append(previous)
            return np.asarray(poses, dtype=np.float32)
        finally:
            capture.release()

    def _postprocess(self, output: np.ndarray, *, keypoints_2d: np.ndarray) -> MotionResult:
        return MotionResult(
            keypoints_2d=keypoints_2d,
            keypoints_3d=align_skeleton_to_y_axis(output),
        )


# y軸中心での向きを揃える関数
def align_skeleton_y_rotation(data):
    """
    4->1,11->14の平均ベクトルがx軸方向に並行になるように補正する

    Parameters:
    data (numpy.ndarray): Input array of shape (N, 17, 3) containing 3D skeleton coordinates.

    Returns:
    numpy.ndarray: Rotated array of shape (N, 17, 3).
    """
    # Compute vectors over all frames
    v1 = np.mean(data[:, 1, :] - data[:, 4, :], axis=0)  # Vector from point 4 to 1
    v2 = np.mean(data[:, 14, :] - data[:, 11, :], axis=0)  # Vector from point 11 to 14

    # Compute the average vector
    v = (v1 + v2) / 2

    # Extract xz components
    v_xz = np.array([v[0], v[2]])

    # Compute rotation angle θ
    theta = -np.arctan2(v_xz[1], v_xz[0])

    # Construct the rotation matrix A around the y-axis
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    A = np.array([
        [cos_theta,  0, sin_theta],
        [0,          1,         0],
        [-sin_theta, 0, cos_theta]
    ])  # Shape: (3, 3)

    # Apply rotation matrix A to all data points
    data_rotated = data @ A  # Shape: (N, 17, 3)

    return data_rotated

# y軸と背骨を並行にする関数
def align_skeleton_to_y_axis(skeleton_data):
    """
    (フレーム数, 17, 3)の3D骨格座標データを、ポイント10からポイント0への平均ベクトルが
    Y軸に並行になるように回転させる関数。

    Parameters:
    - skeleton_data: np.ndarray
        形状 (フレーム数, 17, 3) の3D骨格座標データ

    Returns:
    - rotated_skeleton_data: np.ndarray
        指定の回転を適用した (フレーム数, 17, 3) の3D骨格座標データ
    """
    num_frames, num_joints, num_coords = skeleton_data.shape
    assert num_joints >= 11 and num_coords == 3, "入力データは少なくとも11個の関節と3次元座標が必要です。"

    # 各フレームでポイント10からポイント0へのベクトルを計算
    vectors_10_to_0 = skeleton_data[:, 0, :] - skeleton_data[:, 10, :]

    # ベクトルの平均を計算
    mean_vector = np.mean(vectors_10_to_0, axis=0)

    # 平均ベクトルを正規化
    norm = np.linalg.norm(mean_vector)
    if norm == 0:
        return skeleton_data.copy()
    mean_vector_norm = mean_vector / norm

    # Y軸方向の単位ベクトル
    y_axis = np.array([0, 1, 0])

    # 回転軸を計算（平均ベクトルとY軸の外積）
    rotation_axis = np.cross(mean_vector_norm, y_axis)

    # 外積のノルムが0の場合（既にY軸に平行な場合）、回転不要
    if np.linalg.norm(rotation_axis) == 0:
        rotated_skeleton_data = skeleton_data.copy()
        return rotated_skeleton_data

    # 回転角度を計算
    angle = np.arccos(np.clip(np.dot(mean_vector_norm, y_axis), -1.0, 1.0))

    # 回転軸を正規化
    rotation_axis_norm = rotation_axis / np.linalg.norm(rotation_axis)

    # Rodriguesの回転公式を使用して回転行列を計算
    K = np.array([
        [0, -rotation_axis_norm[2], rotation_axis_norm[1]],
        [rotation_axis_norm[2], 0, -rotation_axis_norm[0]],
        [-rotation_axis_norm[1], rotation_axis_norm[0], 0]
    ])
    I = np.eye(3)
    R = I + np.sin(angle) * K + (1 - np.cos(angle)) * np.dot(K, K)

    # 全フレームに回転行列を適用
    rotated_skeleton_data = np.empty_like(skeleton_data)
    for i in range(num_frames):
        rotated_skeleton_data[i] = np.dot(skeleton_data[i], R.T)

    return rotated_skeleton_data

def pose2d_to_3d(session:ort.InferenceSession,
                poses_2d:np.ndarray,
                # kpt_scores_all:np.ndarray,
                input_len:int=27,
                stride:int=5
                )-> np.ndarray:
    """Convert 2D poses to 3D poses using the MotionBERT model.

    Args:
        session (ort.InferenceSession): MotionBERT session.
        poses_2d (np.ndarray): Input 2D poses of shape (N, 17, 2).
        kpt_scores_all (np.ndarray): Input keypoint confidence scores of shape (N, 17).
    
    Returns:
        np.ndarray: Output 3D poses of shape (N, 17, 3).
    """
    input_name = session.get_inputs()[0].name
    joints_left = [4, 5, 6, 11, 12, 13]
    joints_right = [1, 2, 3, 14, 15, 16]
    windows = []
    for start in range(0, len(poses_2d), stride):
        window = poses_2d[start:start + input_len]
        padding = input_len - len(window)
        if padding:
            window = np.pad(window, ((0, padding), (0, 0), (0, 0)), mode="edge")
        tensor = np.concatenate((window, np.ones((*window.shape[:2], 1))), axis=-1)
        tensor = tensor[None].astype(np.float32)
        flipped = tensor.copy()
        flipped[..., 0] *= -1
        flipped[:, :, joints_left + joints_right] = flipped[:, :, joints_right + joints_left]

        prediction = session.run(None, {input_name: tensor})[0][0]
        flipped_prediction = session.run(None, {input_name: flipped})[0][0]
        flipped_prediction[..., 0] *= -1
        flipped_prediction[:, joints_left + joints_right] = flipped_prediction[
            :, joints_right + joints_left
        ]
        windows.append((prediction + flipped_prediction) / 2)
        if start + input_len >= len(poses_2d):
            break
    return average_overlapping_skeletons(np.stack(windows), stride)[:len(poses_2d)]


def normalize_skeleton(data):
    """
    COCO形式の17点の骨格データを正規化し、オフセットする関数。

    Parameters:
    - data: shape (17, 2) のnumpy配列。各行が[x, y]座標を表す。

    Returns:
    - 正規化およびオフセットされた同じ形状のnumpy配列。
    """
    data = data.copy()  # 元のデータを変更しないようにコピー

    # 正規化に使用するペアのリスト
    pairs = [
        (5, 11),  # 左肩と左腰
        (6, 12),  # 右肩と右腰
        (11, 13), # 左腰と左ひざ
        (12, 14)  # 右腰と右ひざ
    ]

    scale_factor = None

    for idx1, idx2 in pairs:
        point1 = data[idx1]
        point2 = data[idx2]

        # xとyがfloat型かどうかを確認
        if (np.issubdtype(point1[0].dtype, np.floating) and np.issubdtype(point1[1].dtype, np.floating) and
            np.issubdtype(point2[0].dtype, np.floating) and np.issubdtype(point2[1].dtype, np.floating)):
            
            # 欠損値（NaN）がないか確認
            if not (np.isnan(point1).any() or np.isnan(point2).any()):
                # 距離を計算
                distance = np.linalg.norm(point1 - point2)
                if distance != 0:
                    scale_factor = distance * 2
                    break

    if scale_factor is None:
        raise ValueError("有効なペアが見つからず、正規化できません。")

    # データを正規化
    data /= scale_factor

    # 左腰と右腰の中点を計算
    hips = []
    for idx in [11, 12]:
        point = data[idx]
        if (np.issubdtype(point[0].dtype, np.floating) and np.issubdtype(point[1].dtype, np.floating)):
            if not np.isnan(point).any():
                hips.append(point)
    
    if hips:
        hips_midpoint = np.mean(hips, axis=0)
    else:
        hips_midpoint = np.array([0.0, 0.0])

    # オフセットを適用
    data -= hips_midpoint

    return data

def average_overlapping_skeletons(skeleton_data, stride):
    """
    (K, 27, 17, 3)の3D骨格座標データを、重複するフレームを平均して
    (フレーム数, 17, 3)に変換する関数。ウィンドウを進めるフレーム数を
    引数で指定できます。

    Parameters:
    - skeleton_data: np.ndarray
        形状 (K, window_size, 17, 3) の入力データ
        K: ウィンドウ数（window_sizeフレームごとにstrideフレーム進めたデータ）
        window_size: 各ウィンドウのフレーム数（この場合27）
        17: 関節数
        3: 3次元座標 (x, y, z)
    - stride: int
        ウィンドウを進めるフレーム数（kフレーム）

    Returns:
    - averaged_skeletons: np.ndarray
        形状 (フレーム数, 17, 3) の平均化された3D骨格データ
    """
    K, window_size, num_joints, num_coords = skeleton_data.shape

    # 全体のフレーム数を計算
    total_frames = (K - 1) * stride + window_size

    # 各フレームのデータを保存するための配列 (フレーム数, 17, 3)
    summed_skeletons = np.zeros((total_frames, num_joints, num_coords))
    frame_counts = np.zeros(total_frames)

    # 各ウィンドウ (K個) のデータをフレームごとに加算
    for i in range(K):
        start_frame = i * stride
        end_frame = start_frame + window_size
        frames = slice(start_frame, end_frame)

        summed_skeletons[frames] += skeleton_data[i]
        frame_counts[frames] += 1

    # 加算したデータをカウントで割り、平均化
    averaged_skeletons = summed_skeletons / frame_counts[:, np.newaxis, np.newaxis]

    return averaged_skeletons
