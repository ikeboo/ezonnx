import cv2
import numpy as np

from ..core.inferencer import Inferencer
from ..data_classes.depth import MoGe3Result
from ..ops.preprocess import image_from_path, standard_preprocess
from ._moge3_geometry import restore_geometry, voxel_feed

_REPO = "bukuroo/MoGe3-ONNX"
_BASE = "moge3_vitl_base.onnx"
_REFINER = "moge3_vitl_refiner.onnx"


class MoGe3(Inferencer):
    """MoGe-3 ViT-L metric monocular geometry estimation.

    Supply both local ONNX paths for fully offline inference. Keep the
    base graph's external data next to the graph. The refiner is loaded
    only when a call requests one or more refinement steps.
    """

    def __init__(
        self, identifier: str | None = None, *,
        base_onnx_path: str | None = None, refiner_onnx_path: str | None = None,
        device: str = "cpu", cuda: bool | None = None,
    ) -> None:
        self._check_identifier("vitl" if identifier is None else identifier, ["vitl"])
        self._device, self._cuda = device, cuda
        self._refiner_path = refiner_onnx_path
        self._refiner = None
        self._base = (
            self._download_and_compile(_REPO, _BASE, data=True, device=device, cuda=cuda)
            if base_onnx_path is None else
            self._compile_from_path(base_onnx_path, device=device, cuda=cuda)
        )

    def __call__(
        self, input: str | np.ndarray, *, iteration: int = 3,
        size: tuple[int, int] | None = None,
    ) -> MoGe3Result:
        """Estimate depth, geometry and normals at the original image resolution.

        iteration=0 returns the base estimate; larger values rerun the learned
        sparse refiner. size=(width, height) controls the internal token grid.
        Each dimension is rounded to the nearest multiple of 14; the default
        has roughly the pixel area of a 518×518 input and preserves aspect.
        """
        if type(iteration) is not int or iteration < 0:
            raise ValueError("iteration must be a nonnegative integer.")
        image = image_from_path(input)
        tensor = self._preprocess(image, size=size)
        height, width = image.shape[:2]
        feat, coords, logits, normals, scale = self._base.run(
            ["features", "coords", "mask_logits", "normals", "metric_scale"],
            {"image": tensor, "aspect_ratio": np.array(width / height, np.float32)},
        )
        coords = np.ascontiguousarray(coords[0].transpose(1, 2, 0))
        if iteration:
            if self._refiner is None:
                self._refiner = (
                    self._download_and_compile(
                        _REPO, _REFINER, device=self._device, cuda=self._cuda
                    ) if self._refiner_path is None else
                    self._compile_from_path(self._refiner_path, device=self._device, cuda=self._cuda)
                )
            for _ in range(iteration):
                (update,) = self._refiner.run(["update"], voxel_feed(coords, feat))
                coords[..., 2] += update.reshape(coords.shape[:2])
        return self._postprocess(
            (coords, logits[0, 0], normals[0].transpose(1, 2, 0), scale.item()),
            original_img=image,
        )

    def _preprocess(
        self, input: str | np.ndarray, *, size: tuple[int, int] | None = None,
    ) -> np.ndarray:
        image = image_from_path(input)
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("Expected a uint8 BGR image of shape (H, W, 3).")
        height, width = image.shape[:2]
        if size is None:
            ratio = np.sqrt(width / height)
            size = (max(14, round(518 * ratio)), max(14, round(518 / ratio)))
        if (not isinstance(size, tuple) or len(size) != 2
                or any(type(v) is not int or v < 14 for v in size)):
            raise ValueError("size must be a (width, height) tuple of integers >= 14.")
        target = tuple(14 * round(v / 14) for v in size)
        interpolation = (
            cv2.INTER_AREA if target[0] <= width and target[1] <= height else cv2.INTER_LINEAR
        )
        resized = cv2.resize(image, target, interpolation=interpolation)
        return np.ascontiguousarray(standard_preprocess(resized, standardize=False))

    def _postprocess(self, output: tuple, *, original_img: np.ndarray) -> MoGe3Result:
        height, width = original_img.shape[:2]
        depth, inverse, point_map, normals, mask, intrinsics = restore_geometry(
            *output, (width, height)
        )
        return MoGe3Result.from_geometry(
            original_img=original_img,
            depth=depth,
            inverse_depth=inverse,
            point_map=point_map,
            normals=normals,
            mask=mask,
            intrinsics=intrinsics,
        )
