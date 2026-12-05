from pathlib import Path

import numpy as np

from .result import Result


class ReconstructionResult(Result):
    """Colored multi-view reconstruction in the first camera's coordinate system.

    points is (P, 3) float32 in model units, not calibrated meters.
    colors is aligned (P, 3) uint8 RGB; confidence is aligned (P,) float32.
    camera_poses is (N, 4, 4), camera-to-world, for all input frames.
    """

    points: np.ndarray
    colors: np.ndarray
    confidence: np.ndarray
    camera_poses: np.ndarray

    def save_ply(self, path: str | Path) -> None:
        """Write a binary PLY with per-vertex RGB (no extra dependency)."""
        xyz = self.points
        header = (
            "ply\nformat binary_little_endian 1.0\n"
            f"element vertex {len(xyz)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
        )
        dtype = np.dtype([("xyz", "<f4", (3,)), ("rgb", "u1", (3,))])
        with Path(path).open("wb") as out:
            out.write(header.encode("ascii"))
            for start in range(0, len(xyz), 65536):
                stop = min(start + 65536, len(xyz))
                vertices = np.empty(stop - start, dtype=dtype)
                vertices["xyz"] = xyz[start:stop]
                vertices["rgb"] = self.colors[start:stop]
                vertices.tofile(out)
