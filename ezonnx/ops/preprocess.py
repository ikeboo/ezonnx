from os import PathLike
from typing import Tuple, Optional
import cv2
import numpy as np

def image_from_path(image: str | PathLike[str] | np.ndarray, gray_scale: bool = False) -> np.ndarray:
    """Read an image in BGR or grayscale, or use the caller's array."""
    if isinstance(image, (str, PathLike)):
        flag = cv2.IMREAD_GRAYSCALE if gray_scale else cv2.IMREAD_COLOR
        path = str(image)
        image = cv2.imread(path, flag)
        if image is None:
            raise ValueError(f"Failed to read image {path!r}.")
    if not isinstance(image, np.ndarray) or not image.size:
        raise ValueError("Expected an image path or a non-empty NumPy array.")
    return image


def standard_preprocess(image: np.ndarray, 
                        size: Optional[Tuple[int,int]]=None,
                        standardize: bool = True,
                        dim_order: str = 'CHW',
                        mean : Tuple[float,float,float] = (0.485, 0.456, 0.406),
                        std : Tuple[float,float,float] = (0.229, 0.224, 0.225)
                        ) -> np.ndarray:
    """Preprocess the input image for the model.

    Args:
        image (np.ndarray): Input image array. 
        size (Tuple[int]): Target size for the image (height, width).
        standardize (bool): Whether to standardize the image. Default is True.
        dim_order (str): Dimension order for the output tensor. 'CHW' for channel
    
    Returns:
        np.ndarray: Preprocessed image tensor in shape (1, 3, H, W).
    """

    # Convert BGR to RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    # Resize to model input size
    if size is not None:
        image = cv2.resize(image, size)
    # Convert to float32 and scale to [0,1]
    image = image.astype(np.float32) / 255.0
    if standardize:
        # Normalize: channel-wise normalization
        std = np.array(std, dtype=np.float32)
        mean = np.array(mean, dtype=np.float32)
        image = (image - mean) / std
    if dim_order == 'CHW':
        # Convert HWC to CHW
        image = np.transpose(image, (2, 0, 1))
    # Add batch dimension to get (1, 3, H, W)
    image = np.expand_dims(image, axis=0)
    return image

def resize_with_aspect_ratio(
    image: np.ndarray, size: int | tuple[int, int], interpolation: int = cv2.INTER_LINEAR
) -> tuple[np.ndarray, float]:
    """Resize into a (width, height) canvas with padding on the bottom and right."""
    width, height = (size, size) if isinstance(size, int) else size
    original_height, original_width = image.shape[:2]
    ratio = min(width / original_width, height / original_height)
    new_width = max(1, int(original_width * ratio))
    new_height = max(1, int(original_height * ratio))
    resized = cv2.resize(image, (new_width, new_height), interpolation=interpolation)
    padded = np.zeros((height, width, *image.shape[2:]), dtype=image.dtype)
    padded[:new_height, :new_width] = resized
    return padded, ratio


def letterbox(image: np.ndarray,
                   size: int,
                   interpolation: int = cv2.INTER_LINEAR,
                   fill: Tuple[int,int,int] = (0,0,0)
                   ) -> Tuple[np.ndarray, float]:
    """
    単一パスでリサイズ+パディング（レターボックス）。中間画像を作らずwarpAffineで直接描画。
    Returns: padded_image, ratio.
    """
    h, w = image.shape[:2]
    ratio = min(size / w, size / h)

    # 変換行列（拡大縮小 + 平行移動）
    M = np.array([[ratio, 0, 0],
                  [0, ratio, 0]], dtype=np.float32)

    # 出力を先に確保し、warpAffineで直接書き込み（中間画像なし）
    padded = np.full((size, size, image.shape[2] if image.ndim == 3 else 1),
                     fill, dtype=image.dtype)
    cv2.warpAffine(image, M, (size, size),
                   dst=padded,
                   flags=interpolation,
                   borderMode=cv2.BORDER_CONSTANT,
                   borderValue=fill)
    return padded, ratio

# Convert COCO keypoints to H36M keypoints-------------------------
h36m_coco_order = [9, 11, 14, 12, 15, 13, 16, 4, 1, 5, 2, 6, 3]
coco_order = [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
spple_keypoints = [10, 8, 0, 7]

def coco_h36m(keypoints: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    '''
    Convert COCO keypoints to H36M keypoints
    
    Args:
        keypoints (np.ndarray): Array of COCO keypoints in shape (T, 17, 2)
    
    Returns:
        keypoints_h36m (np.ndarray): Array of H36M keypoints in shape (T, 17, 2)
        valid_frames (np.ndarray): Array of valid frame
    '''
    temporal = keypoints.shape[0]
    keypoints_h36m = np.zeros_like(keypoints, dtype=np.float32)
    htps_keypoints = np.zeros((temporal, 4, 2), dtype=np.float32)

    # htps_keypoints: head, thorax, pelvis, spine
    htps_keypoints[:, 0, 0] = np.mean(keypoints[:, 1:5, 0], axis=1, dtype=np.float32)
    htps_keypoints[:, 0, 1] = np.sum(keypoints[:, 1:3, 1], axis=1, dtype=np.float32) - keypoints[:, 0, 1]
    htps_keypoints[:, 1, :] = np.mean(keypoints[:, 5:7, :], axis=1, dtype=np.float32)
    htps_keypoints[:, 1, :] += (keypoints[:, 0, :] - htps_keypoints[:, 1, :]) / 3

    htps_keypoints[:, 2, :] = np.mean(keypoints[:, 11:13, :], axis=1, dtype=np.float32)
    htps_keypoints[:, 3, :] = np.mean(keypoints[:, [5, 6, 11, 12], :], axis=1, dtype=np.float32)

    keypoints_h36m[:, spple_keypoints, :] = htps_keypoints
    keypoints_h36m[:, h36m_coco_order, :] = keypoints[:, coco_order, :]

    keypoints_h36m[:, 9, :] -= (keypoints_h36m[:, 9, :] - np.mean(keypoints[:, 5:7, :], axis=1, dtype=np.float32)) / 4
    keypoints_h36m[:, 7, 0] += 2*(keypoints_h36m[:, 7, 0] - np.mean(keypoints_h36m[:, [0, 8], 0], axis=1, dtype=np.float32))
    keypoints_h36m[:, 8, 1] -= (np.mean(keypoints[:, 1:3, 1], axis=1, dtype=np.float32) - keypoints[:, 0, 1])*2/3

    # half body: the joint of ankle and knee equal to hip
    # keypoints_h36m[:, [2, 3]] = keypoints_h36m[:, [1, 1]]
    # keypoints_h36m[:, [5, 6]] = keypoints_h36m[:, [4, 4]]

    valid_frames = np.where(np.sum(keypoints_h36m.reshape(-1, 34), axis=1) != 0)[0]
    
    return keypoints_h36m, valid_frames