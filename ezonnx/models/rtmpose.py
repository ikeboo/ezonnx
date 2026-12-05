from collections.abc import Callable, Sequence
from typing import Tuple

import cv2
import numpy as np

from ..core.inferencer import Inferencer
from ..data_classes.object_detection import ObjectDetectionResult, PoseDetectionResult
from ..ops.preprocess import image_from_path
from .rtmdet import RTMDet


class RTMPose(Inferencer):
    """Estimate keypoints inside person boxes supplied by a detector or the caller."""

    repo_id = "bukuroo/RTMPose-ONNX"
    model_slug = "rtmpose"
    identifiers = ("s", "m", "l", "x", "m-hand", "m-wholebody")
    default_identifier = "m"
    default_keypoint_count = 17
    coordinate_count = 2
    default_iou_thresh = 0.6

    def __init__(
        self,
        identifier: str | None = None,
        *,
        onnx_path: str | None = None,
        person_detector: Callable[[np.ndarray], ObjectDetectionResult] | None = None,
        person_detector_onnx_path: str | None = None,
        person_label: int | None = None,
        keypoint_thresh: float = 0.3,
        iou_thresh: float | None = None,
        quantize: str | None = None,
        device: str = "cpu",
        cuda: bool | None = None,
    ) -> None:
        if person_detector is not None and person_detector_onnx_path is not None:
            raise ValueError("Supply either person_detector or person_detector_onnx_path.")
        if onnx_path is None:
            identifier = self.default_identifier if identifier is None else identifier
            self._check_identifier(identifier, self.identifiers)
            self.sess = self._load_published(identifier, quantize, device=device, cuda=cuda)
        else:
            self.sess = self._compile_from_path(onnx_path, device=device, cuda=cuda)

        model_input = self.sess.get_inputs()[0]
        height, width = model_input.shape[2:]
        self.input_size_wh = (width, height)
        self.input_name = model_input.name
        keypoint_count = self.sess.get_outputs()[0].shape[1]
        if isinstance(keypoint_count, int):
            self._keypoint_count = keypoint_count
        else:
            self._keypoint_count = {"m-hand": 21, "m-wholebody": 133}.get(
                identifier, self.default_keypoint_count
            )
        self.keypoint_thresh = keypoint_thresh
        self._person_label = person_label
        self._person_detector = person_detector
        self._person_detector_onnx_path = person_detector_onnx_path
        self._iou_thresh = self.default_iou_thresh if iou_thresh is None else iou_thresh
        self._device = device
        self._cuda = cuda

    def _load_published(
        self, identifier: str, quantize: str | None, *, device: str, cuda: bool | None
    ):
        self._check_quantize(quantize, (None,))
        return self._download_and_compile(
            self.repo_id, f"{self.model_slug}_{identifier}.onnx", device=device, cuda=cuda
        )

    def __call__(
        self,
        input: str | np.ndarray,
        *,
        boxes: np.ndarray | Sequence[Sequence[float]] | None = None,
    ) -> PoseDetectionResult:
        image = image_from_path(input)
        if boxes is None:
            if self._person_detector is None:
                self._person_detector = RTMDet(
                    "m-person", onnx_path=self._person_detector_onnx_path,
                    iou_thresh=self._iou_thresh, device=self._device, cuda=self._cuda,
                )
            detections = self._person_detector(image)
            boxes = detections.boxes
            scores = detections.scores
            if self._person_label is not None:
                selected = detections.labels == self._person_label
                boxes, scores = boxes[selected], scores[selected]
        else:
            boxes = np.asarray(boxes, dtype=np.float32)
            if boxes.size == 0:
                boxes = boxes.reshape(0, 4)
            if boxes.ndim != 2 or boxes.shape[1] != 4:
                raise ValueError("boxes must have shape (N, 4) in xyxy order.")
            scores = np.ones(len(boxes), dtype=np.float32)

        height, width = image.shape[:2]
        finite = np.isfinite(boxes).all(axis=1)
        boxes, scores = boxes[finite], scores[finite]
        boxes = np.clip(boxes, 0, [width, height, width, height])
        pixels = boxes.astype(int)
        valid = (pixels[:, 2:] > pixels[:, :2]).all(axis=1)
        boxes, scores = boxes[valid], scores[valid]
        output = [self._estimate_keypoints(image, box) for box in boxes]
        return self._postprocess(output, original_img=image, boxes=boxes, scores=scores)

    def _preprocess(
        self, input: str | np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        image = image_from_path(input)
        height, width = image.shape[:2]
        center, scale = self._bbox_xyxy2cs(np.array([0, 0, width, height]))
        resized, scale = self._top_down_affine(self.input_size_wh, scale, center, image)
        # These exports take BGR channels with pixel-space normalization.
        mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
        std = np.array([58.395, 57.12, 57.375], dtype=np.float32)
        tensor = ((resized - mean) / std).transpose(2, 0, 1)[None]
        return tensor, center, scale

    def _estimate_keypoints(
        self, image: np.ndarray, box: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        x1, y1, x2, y2 = box.astype(int)
        tensor, center, scale = self._preprocess(image[y1:y2, x1:x2])
        output = self.sess.run(None, {self.input_name: tensor})
        keypoints, scores = self._decode_keypoints(output, center=center, scale=scale)
        keypoints[..., :2] += (x1, y1)
        return keypoints[0], scores.reshape(-1)

    def _decode_keypoints(
        self, output: list[np.ndarray], *, center: np.ndarray, scale: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        keypoints, scores = self._decode(*output, simcc_split_ratio=2.0)
        return keypoints / self.input_size_wh * scale + center - scale / 2, scores

    def _postprocess(
        self,
        output: list[tuple[np.ndarray, np.ndarray]],
        *,
        original_img: np.ndarray,
        boxes: np.ndarray,
        scores: np.ndarray,
    ) -> PoseDetectionResult:
        if output:
            points, confidence = zip(*output)
            keypoints = np.asarray(points, dtype=np.float32)
            keypoint_scores = np.asarray(confidence, dtype=np.float32)
        else:
            keypoints = np.empty(
                (0, self._keypoint_count, self.coordinate_count), dtype=np.float32
            )
            keypoint_scores = np.empty((0, self._keypoint_count), dtype=np.float32)
        return PoseDetectionResult(
            original_img=original_img,
            boxes=boxes.astype(np.float32, copy=False),
            scores=scores,
            keypoints=keypoints,
            keypoint_scores=keypoint_scores,
            keypoint_thresh=self.keypoint_thresh,
        )

    def _bbox_xyxy2cs(self,bbox: np.ndarray,
                    padding: float = 1.) -> Tuple[np.ndarray, np.ndarray]:
        """Transform the bbox format from (x,y,w,h) into (center, scale)

        Args:
            bbox (ndarray): Bounding box(es) in shape (4,) or (n, 4), formatted
                as (left, top, right, bottom)
            padding (float): BBox padding factor that will be multilied to scale.
                Default: 1.0

        Returns:
            tuple: A tuple containing center and scale.
            - np.ndarray[float32]: Center (x, y) of the bbox in shape (2,) or
                (n, 2)
            - np.ndarray[float32]: Scale (w, h) of the bbox in shape (2,) or
                (n, 2)
        """
        # convert single bbox from (4, ) to (1, 4)
        dim = bbox.ndim
        if dim == 1:
            bbox = bbox[None, :]

        # get bbox center and scale
        x1, y1, x2, y2 = np.hsplit(bbox, [1, 2, 3])
        center = np.hstack([x1 + x2, y1 + y2]) * 0.5
        scale = np.hstack([x2 - x1, y2 - y1]) * padding

        if dim == 1:
            center = center[0]
            scale = scale[0]

        return center, scale


    def _fix_aspect_ratio(self,bbox_scale: np.ndarray,
                        aspect_ratio: float) -> np.ndarray:
        """Extend the scale to match the given aspect ratio.

        Args:
            scale (np.ndarray): The image scale (w, h) in shape (2, )
            aspect_ratio (float): The ratio of ``w/h``

        Returns:
            np.ndarray: The reshaped image scale in (2, )
        """
        w, h = np.hsplit(bbox_scale, [1])
        bbox_scale = np.where(w > h * aspect_ratio,
                            np.hstack([w, w / aspect_ratio]),
                            np.hstack([h * aspect_ratio, h]))
        return bbox_scale


    def _rotate_point(self,pt: np.ndarray, angle_rad: float) -> np.ndarray:
        """Rotate a point by an angle.

        Args:
            pt (np.ndarray): 2D point coordinates (x, y) in shape (2, )
            angle_rad (float): rotation angle in radian

        Returns:
            np.ndarray: Rotated point in shape (2, )
        """
        sn, cs = np.sin(angle_rad), np.cos(angle_rad)
        rot_mat = np.array([[cs, -sn], [sn, cs]])
        return rot_mat @ pt

    
    def _get_3rd_point(self,a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """To calculate the affine matrix, three pairs of points are required. This
        function is used to get the 3rd point, given 2D points a & b.

        The 3rd point is defined by rotating vector `a - b` by 90 degrees
        anticlockwise, using b as the rotation center.

        Args:
            a (np.ndarray): The 1st point (x,y) in shape (2, )
            b (np.ndarray): The 2nd point (x,y) in shape (2, )

        Returns:
            np.ndarray: The 3rd point.
        """
        direction = a - b
        c = b + np.r_[-direction[1], direction[0]]
        return c

    def _get_warp_matrix(self,
                        center: np.ndarray,
                        scale: np.ndarray,
                        rot: float,
                        output_size: Tuple[int, int],
                        shift: Tuple[float, float] = (0., 0.),
                        inv: bool = False) -> np.ndarray:
        """Calculate the affine transformation matrix that can warp the bbox area
        in the input image to the output size.

        Args:
            center (np.ndarray[2, ]): Center of the bounding box (x, y).
            scale (np.ndarray[2, ]): Scale of the bounding box
                wrt [width, height].
            rot (float): Rotation angle (degree).
            output_size (np.ndarray[2, ] | list(2,)): Size of the
                destination heatmaps.
            shift (0-100%): Shift translation ratio wrt the width/height.
                Default (0., 0.).
            inv (bool): Option to inverse the affine transform direction.
                (inv=False: src->dst or inv=True: dst->src)

        Returns:
            np.ndarray: A 2x3 transformation matrix
        """
        shift = np.array(shift)
        src_w = scale[0]
        dst_w = output_size[0]
        dst_h = output_size[1]

        # compute transformation matrix
        rot_rad = np.deg2rad(rot)
        src_dir = self._rotate_point(np.array([0., src_w * -0.5]), rot_rad)
        dst_dir = np.array([0., dst_w * -0.5])

        # get four corners of the src rectangle in the original image
        src = np.zeros((3, 2), dtype=np.float32)
        src[0, :] = center + scale * shift
        src[1, :] = center + src_dir + scale * shift
        src[2, :] = self._get_3rd_point(src[0, :], src[1, :])

        # get four corners of the dst rectangle in the input image
        dst = np.zeros((3, 2), dtype=np.float32)
        dst[0, :] = [dst_w * 0.5, dst_h * 0.5]
        dst[1, :] = np.array([dst_w * 0.5, dst_h * 0.5]) + dst_dir
        dst[2, :] = self._get_3rd_point(dst[0, :], dst[1, :])

        if inv:
            warp_mat = cv2.getAffineTransform(np.float32(dst), np.float32(src))
        else:
            warp_mat = cv2.getAffineTransform(np.float32(src), np.float32(dst))

        return warp_mat

    def _top_down_affine(self,
                        input_size: dict, bbox_scale: dict, bbox_center: dict,
                        img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Get the bbox image as the model input by affine transform.

        Args:
            input_size (dict): The input size of the model.
            bbox_scale (dict): The bbox scale of the img.
            bbox_center (dict): The bbox center of the img.
            img (np.ndarray): The original image.

        Returns:
            tuple: A tuple containing center and scale.
            - np.ndarray[float32]: img after affine transform.
            - np.ndarray[float32]: bbox scale after affine transform.
        """
        w, h = input_size
        warp_size = (int(w), int(h))

        # reshape bbox to fixed aspect ratio
        bbox_scale = self._fix_aspect_ratio(bbox_scale, aspect_ratio=w / h)

        # get the affine matrix
        center = bbox_center
        scale = bbox_scale
        rot = 0
        warp_mat = self._get_warp_matrix(center, scale, rot, output_size=(w, h))

        # do affine transform
        img = cv2.warpAffine(img, warp_mat, warp_size, flags=cv2.INTER_LINEAR)

        return img, bbox_scale

    def _get_simcc_maximum(self,simcc_x: np.ndarray,
                        simcc_y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Get maximum response location and value from simcc representations.

        Note:
            instance number: N
            num_keypoints: K
            heatmap height: H
            heatmap width: W

        Args:
            simcc_x (np.ndarray): x-axis SimCC in shape (K, Wx) or (N, K, Wx)
            simcc_y (np.ndarray): y-axis SimCC in shape (K, Wy) or (N, K, Wy)

        Returns:
            tuple:
            - locs (np.ndarray): locations of maximum heatmap responses in shape
                (K, 2) or (N, K, 2)
            - vals (np.ndarray): values of maximum heatmap responses in shape
                (K,) or (N, K)
        """
        N, K, Wx = simcc_x.shape
        simcc_x = simcc_x.reshape(N * K, -1)
        simcc_y = simcc_y.reshape(N * K, -1)

        # get maximum value locations
        x_locs = np.argmax(simcc_x, axis=1)
        y_locs = np.argmax(simcc_y, axis=1)
        locs = np.stack((x_locs, y_locs), axis=-1).astype(np.float32)
        max_val_x = np.amax(simcc_x, axis=1)
        max_val_y = np.amax(simcc_y, axis=1)

        # get maximum value across x and y axis
        mask = max_val_x > max_val_y
        max_val_x[mask] = max_val_y[mask]
        vals = max_val_x
        locs[vals <= 0.] = -1

        # reshape
        locs = locs.reshape(N, K, 2)
        vals = vals.reshape(N, K)

        return locs, vals

    def _decode(self,simcc_x: np.ndarray, simcc_y: np.ndarray,
            simcc_split_ratio) -> Tuple[np.ndarray, np.ndarray]:
        """Modulate simcc distribution with Gaussian.

        Args:
            simcc_x (np.ndarray[K, Wx]): model predicted simcc in x.
            simcc_y (np.ndarray[K, Wy]): model predicted simcc in y.
            simcc_split_ratio (int): The split ratio of simcc.

        Returns:
            tuple: A tuple containing center and scale.
            - np.ndarray[float32]: keypoints in shape (K, 2) or (n, K, 2)
            - np.ndarray[float32]: scores in shape (K,) or (n, K)
        """
        keypoints, scores = self._get_simcc_maximum(simcc_x, simcc_y)
        keypoints /= simcc_split_ratio

        return keypoints, scores
