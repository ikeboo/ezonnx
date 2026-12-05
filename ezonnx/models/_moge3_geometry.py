"""NumPy geometry and sparse voxel tables for the MoGe-3 ONNX graphs."""
from itertools import product

import cv2
import numpy as np
from scipy.optimize import least_squares

_OFFSETS = tuple(product((-1, 0, 1), repeat=3))


def _neighbors(coords: np.ndarray) -> np.ndarray:
    """Look up 3×3×3 neighbors; missing entries index an appended zero row."""
    dims = coords.max(axis=0) + 1
    stride = np.array([dims[1] * dims[2], dims[2], 1], dtype=np.int64)
    keys = coords @ stride
    order = keys.argsort()
    sorted_keys = keys[order]
    neighbors = np.full((len(coords), 27), len(coords), dtype=np.int64)
    for tap, offset in enumerate(_OFFSETS):
        candidate = coords + offset
        valid = ((0 <= candidate) & (candidate < dims)).all(axis=1)
        rows = np.flatnonzero(valid)
        targets = keys[rows] + np.dot(offset, stride)
        indices = np.searchsorted(sorted_keys, targets).clip(0, len(coords) - 1)
        found = targets == sorted_keys[indices]
        neighbors[rows[found], tap] = order[indices[found]]
    return neighbors


def voxel_feed(coords: np.ndarray, features: np.ndarray) -> dict[str, np.ndarray]:
    """Prepare neighbor, mean-pooling and nearest-upsample slots for one update."""
    h, w = coords.shape[:2]
    z = np.rint(coords[..., 2] * 256).astype(np.int64)
    y, x = np.indices((h, w), dtype=np.int64)
    coords_3d = np.stack((y, x, z - z.min()), axis=-1).reshape(-1, 3)
    _, c, fh, fw = features.shape
    if (h, w) != (16 * fh, 16 * fw):
        raise ValueError("MoGe-3 coordinate map must be 16 times the feature grid.")
    feed = {
        "feats": coords.reshape(-1, 3),
        "encoder": np.ascontiguousarray(features.reshape(c, -1).T),
    }
    for level in range(5):
        feed[f"neighbors{level}"] = _neighbors(coords_3d)
        if level == 4:
            feed["encoder_index"] = coords_3d[:, 0] * fw + coords_3d[:, 1]
            break
        coarse, parents, counts = np.unique(
            coords_3d // 2, axis=0, return_inverse=True, return_counts=True
        )
        parents = parents.reshape(-1)
        order = np.argsort(parents, kind="stable")
        start = np.cumsum(counts) - counts
        slots = np.arange(len(order)) - start[parents[order]]
        children = np.full((len(coarse), 8), len(coords_3d), dtype=np.int64)
        children[parents[order], slots] = order
        feed[f"parents{level}"] = parents.astype(np.int64, copy=False)
        feed[f"children{level}"] = children
        feed[f"counts{level}"] = counts[:, None].astype(np.float32)
        coords_3d = coarse
    return feed


def recover_camera(points: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    """Fit normalized focal and z shift using the MoGe projection objective."""
    h, w = mask.shape
    # Match upstream PyTorch nearest-neighbor sampling at 64 by 64.
    y = np.arange(64) * h // 64
    x = np.arange(64) * w // 64
    sy, sx = np.meshgrid(y, x, indexing="ij")
    good = mask[sy, sx]
    sample = points[sy, sx][good].astype(np.float64)
    if len(sample) < 4:
        return 1., 0.
    uv = np.stack((2 * sx + 1 - w, 2 * sy + 1 - h), axis=-1)[good] / np.hypot(w, h)
    xy, z = sample[:, :2], sample[:, 2]

    def fit(shift):
        shifted = z + shift[0]
        shifted = np.where(abs(shifted) < 1e-8, np.copysign(1e-8, shifted), shifted)
        projected = xy / shifted[:, None]
        focal = np.sum(projected * uv) / max(np.sum(projected * projected), 1e-12)
        return focal, projected

    def residual(shift):
        focal, projected = fit(shift)
        return (focal * projected - uv).ravel()

    shift = least_squares(residual, [0.], method="lm", ftol=1e-3).x
    focal, _ = fit(shift)
    if not np.isfinite(focal) or focal <= 0 or not np.isfinite(shift[0]):
        return 1., 0.
    return float(focal), float(shift[0])


def restore_geometry(coords, mask_logits, normals, metric_scale, size):
    coords = cv2.resize(coords, size, interpolation=cv2.INTER_LINEAR)
    mask = cv2.resize(mask_logits, size, interpolation=cv2.INTER_LINEAR) > 0
    normals = cv2.resize(normals, size, interpolation=cv2.INTER_LINEAR)
    width, height = size
    with np.errstate(over="ignore", invalid="ignore"):
        z = np.exp(coords[..., 2])
        affine_points = np.concatenate((coords[..., :2] * z[..., None], z[..., None]), axis=-1)
    mask &= np.isfinite(affine_points).all(axis=-1)
    focal, shift = recover_camera(affine_points, mask)
    fx = focal * np.hypot(width, height) / (2 * width)
    fy = focal * np.hypot(width, height) / (2 * height)
    intrinsics = np.array([[fx, 0, .5], [0, fy, .5], [0, 0, 1]], dtype=np.float32)
    depth = (z + shift) * np.float32(metric_scale)
    mask &= np.isfinite(depth) & (depth > 0)
    depth[~mask] = np.inf
    safe_depth = np.where(mask, depth, 0)
    x = ((np.arange(width, dtype=np.float32) + .5) / width - .5) / fx
    y = ((np.arange(height, dtype=np.float32) + .5) / height - .5) / fy
    points = np.stack((safe_depth * x[None, :], safe_depth * y[:, None], safe_depth), axis=-1)
    points[~mask] = np.inf
    normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-12)
    normals[~mask] = 0
    inverse = np.divide(1., safe_depth, out=np.zeros_like(safe_depth), where=mask)
    return depth, inverse, points, normals, mask, intrinsics
