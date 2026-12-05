from collections.abc import Iterable
from itertools import chain
from os import PathLike

import numpy as np
import onnxruntime as ort
from PIL import Image

from ..core.downloader import get_weights
from ..core.inferencer import Inferencer
from ..data_classes.reconstruction import ReconstructionResult
from ..ops.preprocess import image_from_path

_REPO = "bukuroo/ABot-Recon-ONNX"
_H, _W = 280, 504
_MAX_HISTORY = 11


def _rope_grid() -> np.ndarray:
    # The first five tokens are registers. Patch positions start after them.
    y, x = np.indices((_H // 14, _W // 14)).reshape(2, -1) + 5
    spatial = [np.concatenate((np.arange(5), axis)) for axis in (y, x)]
    freq = 10000.0 ** (-np.arange(0, 22, 2) / 22)
    return np.concatenate([axis[:, None] * freq for axis in spatial], axis=1)


_SPATIAL_PHASE = _rope_grid()
_TIME_FREQ = 10000.0 ** (-np.arange(0, 20, 2) / 20)


def _rope_at(index: int) -> tuple[np.ndarray, np.ndarray]:
    time = np.broadcast_to(index * _TIME_FREQ, (len(_SPATIAL_PHASE), 10))
    angles = np.concatenate((time, _SPATIAL_PHASE), axis=-1)[None, None]
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def _advance_cache(cache: np.ndarray, current: np.ndarray, keep: int) -> np.ndarray:
    return np.concatenate((cache[:, :, :, -keep:], current), axis=3)


def _session_options() -> ort.SessionOptions:
    options = ort.SessionOptions()
    # Multiple concurrent sessions otherwise keep separate packed copies of
    # this over 4 GB model and each spin up their own full-size thread pool.
    options.add_session_config_entry("session.disable_prepacking", "1")
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.enable_mem_pattern = False
    options.enable_cpu_mem_arena = False
    options.intra_op_num_threads = 4
    return options


class ABotRecon(Inferencer):
    """ABot-Recon streaming 3D reconstruction from overlapping, ordered views.

    Runs the released 12-frame local-context model (without optional loop
    closure). Independent calls start at the identity camera pose. Weights
    are CC BY-NC 4.0, not covered by ezonnx's code license.
    """

    def __init__(
        self,
        identifier: str | None = None,
        *,
        encoder_onnx_path: str | PathLike[str] | None = None,
        decoder_onnx_path: str | PathLike[str] | None = None,
        heads_onnx_path: str | PathLike[str] | None = None,
        pose_onnx_path: str | PathLike[str] | None = None,
        device: str = "cpu",
        cuda: bool | None = None,
    ) -> None:
        self._check_identifier("default" if identifier is None else identifier, ["default"])
        self._check_device(device)
        self._sessions = {}
        for role, path in (
            ("encoder", encoder_onnx_path), ("decoder", decoder_onnx_path),
            ("heads", heads_onnx_path), ("pose", pose_onnx_path),
        ):
            if path is None:
                name = f"abot-recon_default_{role}.onnx"
                path = get_weights(_REPO, name)
                get_weights(_REPO, f"{name}_data")
            self._sessions[role] = self._compile_from_path(
                path, device=device, cuda=cuda, make_session_options=_session_options, submodel_name=role,
            )

    def __call__(
        self,
        input: Iterable[str | PathLike[str] | np.ndarray],
        *,
        confidence_threshold: float = 0.0,
        point_stride: int = 1,
    ) -> ReconstructionResult:
        """Run on at least two same-size images, in capture order.

        Paths or uint8 OpenCV BGR arrays are accepted. point_stride subsamples
        the output in each pixel axis without changing the model or trajectory.
        """
        if isinstance(input, (str, PathLike)) or (isinstance(input, np.ndarray) and input.ndim != 4):
            raise ValueError("Pass at least two images as an iterable.")
        if not 0 <= confidence_threshold <= 1:
            raise ValueError("confidence_threshold must be in [0, 1].")
        if type(point_stride) is not int or point_stride < 1:
            raise ValueError("point_stride must be a positive integer.")
        frames = iter(input)
        # Validate both required frames before running the large model.
        first = next(frames, None)
        second = next(frames, None)
        if first is None or second is None:
            raise ValueError("Pass at least two images as an iterable.")
        first, second = image_from_path(first), image_from_path(second)
        reference_size = first.shape[:2]
        if second.shape[:2] != reference_size:
            raise ValueError("All frames must have the same height and width.")

        points, colors, scores, poses = [], [], [], []
        tokens = len(_SPATIAL_PHASE)
        key = np.zeros((18, 1, 16, 0, 64), np.float32)
        value = np.zeros_like(key)
        prev_camera = None
        history = np.empty((1, 0, 512), np.float32)
        camera_to_world = np.eye(4, dtype=np.float32)
        for index, frame in enumerate(chain((first, second), frames)):
            image = image_from_path(frame)
            if image.shape[:2] != reference_size:
                raise ValueError("All frames must have the same height and width.")
            tensor, rgb, valid_rows = self._preprocess(image)
            [features] = self._sessions["encoder"].run(["features"], {"image": tensor})
            cos, sin = _rope_at(index)
            decoded, new_key, new_value = self._sessions["decoder"].run(
                ["decoded", "new_key", "new_value"],
                {"features": features, "key": key, "value": value, "cos": cos, "sin": sin},
            )
            keep = (_MAX_HISTORY - 1) * tokens
            key = _advance_cache(key, new_key, keep)
            value = _advance_cache(value, new_value, keep)
            local_points, confidence, camera = self._sessions["heads"].run(
                ["local_points", "confidence", "camera"], {"decoded": decoded},
            )
            if prev_camera is not None:
                relative, history = self._sessions["pose"].run(
                    ["relative_pose", "next_history"],
                    {"previous": prev_camera, "current": camera, "history": history[:, -9:]},
                )
                camera_to_world = camera_to_world @ relative
            prev_camera = camera
            poses.append(camera_to_world)
            selected = self._select_world_points(
                local_points, rgb, confidence, valid_rows, camera_to_world,
                confidence_threshold, point_stride,
            )
            for target, data in zip((points, colors, scores), selected):
                target.append(data)
        return self._postprocess((points, colors, scores, poses))

    def _preprocess(self, input: np.ndarray) -> tuple[np.ndarray, np.ndarray, slice]:
        if input.ndim != 3 or input.shape[2] != 3 or input.dtype != np.uint8:
            raise ValueError("Expected uint8 BGR frames with shape (H, W, 3).")
        h, w = input.shape[:2]
        height = max(1, round(h * _W / w))
        float_rgb = input[..., ::-1].astype(np.float32) / 255.0
        # PIL float-mode bicubic preserves the upstream antialiasing and
        # overshoot, unlike resizing directly in uint8 or clamping the tensor.
        resized = np.stack([
            np.asarray(Image.fromarray(float_rgb[..., c]).resize((_W, height), Image.Resampling.BICUBIC))
            for c in range(3)
        ], axis=-1)
        valid = slice(0, _H)
        if height > _H:
            start = round((height - _H) * 0.5)
            resized = resized[start : start + _H]
        elif height < _H:
            start = (_H - height) // 2
            valid = slice(start, start + height)
            padded = np.empty((_H, _W, 3), dtype=np.float32)
            padded[:] = (0.485, 0.456, 0.406)
            padded[valid] = resized
            resized = padded
        image = np.ascontiguousarray(resized.transpose(2, 0, 1)[None])
        rgb = np.rint(np.clip(resized, 0, 1) * 255).astype(np.uint8)
        return image, rgb, valid

    @staticmethod
    def _select_world_points(local, rgb, conf, rows, pose, threshold, stride):
        sample = (slice(rows.start, rows.stop, stride), slice(None, None, stride))
        local, rgb, conf = local[sample], rgb[sample], conf[sample]
        valid = np.isfinite(local).all(axis=-1) & np.isfinite(conf)
        valid &= (local[..., 2] > 0) & (conf >= threshold)
        world = local[valid] @ pose[:3, :3].T + pose[:3, 3]
        return world, rgb[valid], conf[valid]

    def _postprocess(self, output: tuple) -> ReconstructionResult:
        points, colors, scores, poses = output
        return ReconstructionResult(
            points=np.concatenate(points),
            colors=np.concatenate(colors),
            confidence=np.concatenate(scores),
            camera_poses=np.stack(poses),
        )
