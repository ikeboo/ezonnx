import numpy as np
import cv2

from ..core.inferencer import Inferencer
from ..data_classes.segmentation import PromptSegmentationResult, SAMEmbeddingResult
from ..ops.preprocess import image_from_path, standard_preprocess


class SAM2Encoder(Inferencer):
    """Encode an image for SAM2 prompt segmentation."""

    repo_id = "bukuroo/SAM2-ONNX"
    model_slug = "sam2"
    identifiers = ("tiny", "small", "base-plus", "large")
    default_identifier = "tiny"
    feature_indices = (2, 0, 1)

    def __init__(
        self,
        identifier: str | None = None,
        *,
        onnx_path: str | None = None,
        device: str = "cpu",
        cuda: bool | None = None,
    ) -> None:
        if onnx_path is None:
            identifier = self.default_identifier if identifier is None else identifier
            self._check_identifier(identifier, self.identifiers)
            self.sess = self._download_and_compile(
                self.repo_id,
                f"{self.model_slug}_{identifier}_encoder.onnx",
                device=device,
                cuda=cuda,
            )
        else:
            self.sess = self._compile_from_path(onnx_path, device=device, cuda=cuda)

        model_input = self.sess.get_inputs()[0]
        self.input_name = model_input.name
        self.input_size = tuple(model_input.shape[2:])

    def __call__(self, input: str | np.ndarray) -> SAMEmbeddingResult:
        image = image_from_path(input)
        output = self.sess.run(None, {self.input_name: self._preprocess(image)})
        return self._postprocess(output, original_img=image)

    def _preprocess(self, input: str | np.ndarray) -> np.ndarray:
        height, width = self.input_size
        return standard_preprocess(image_from_path(input), (width, height))

    def _postprocess(
        self, output: list[np.ndarray], *, original_img: np.ndarray
    ) -> SAMEmbeddingResult:
        embedding, high_res_0, high_res_1 = (output[i] for i in self.feature_indices)
        return SAMEmbeddingResult(
            original_img=original_img,
            input_size=self.input_size,
            embedding=embedding,
            high_res_features=(high_res_0, high_res_1),
        )


class SAM2Decoder(Inferencer):
    """Segment one object from its image embedding and prompts."""

    repo_id = SAM2Encoder.repo_id
    model_slug = SAM2Encoder.model_slug
    identifiers = SAM2Encoder.identifiers
    default_identifier = SAM2Encoder.default_identifier
    default_mask_thresh = 0.0
    uses_original_size = True

    def __init__(
        self,
        identifier: str | None = None,
        *,
        onnx_path: str | None = None,
        mask_thresh: float | None = None,
        device: str = "cpu",
        cuda: bool | None = None,
    ) -> None:
        if onnx_path is None:
            identifier = self.default_identifier if identifier is None else identifier
            self._check_identifier(identifier, self.identifiers)
            self.sess = self._download_and_compile(
                self.repo_id,
                f"{self.model_slug}_{identifier}_decoder.onnx",
                device=device,
                cuda=cuda,
            )
        else:
            self.sess = self._compile_from_path(onnx_path, device=device, cuda=cuda)

        self.mask_thresh = self.default_mask_thresh if mask_thresh is None else mask_thresh
        self.input_names = [value.name for value in self.sess.get_inputs()]

    def __call__(
        self,
        input: SAMEmbeddingResult,
        *,
        points: np.ndarray | None = None,
        point_labels: np.ndarray | None = None,
        box: np.ndarray | tuple[float, float, float, float] | None = None,
        object_id: int = 0,
    ) -> PromptSegmentationResult:
        tensors = self._preprocess(input, points=points, point_labels=point_labels, box=box)
        original_img = input.original_img
        if not tensors:
            return PromptSegmentationResult.empty(original_img)
        output = self.sess.run(None, dict(zip(self.input_names, tensors)))
        return self._postprocess(output, original_img=original_img, object_id=object_id)

    def _preprocess(
        self,
        input: SAMEmbeddingResult,
        *,
        points: np.ndarray | None,
        point_labels: np.ndarray | None,
        box: np.ndarray | tuple[float, float, float, float] | None,
    ) -> list[np.ndarray]:
        coords = np.empty((0, 2), np.float32) if points is None else np.asarray(points, np.float32)
        if coords.ndim != 2 or coords.shape[1] != 2:
            raise ValueError("points must have shape (N, 2) with (x, y) coordinates.")
        labels = (
            np.ones(len(coords), np.float32)
            if point_labels is None
            else np.asarray(point_labels, np.float32)
        )
        if labels.shape != (len(coords),) or not np.isin(labels, [0, 1]).all():
            raise ValueError("point_labels must be 0 or 1, with one label per point.")
        if box is not None:
            coords = np.concatenate((coords, np.asarray(box, np.float32).reshape(2, 2)))
            labels = np.append(labels, np.array([2, 3], np.float32))
        if len(coords) == 0:
            return []

        height, width = input.original_img.shape[:2]
        input_height, input_width = input.input_size
        scale = np.array([input_width / width, input_height / height], dtype=np.float32)
        tensors = [
            input.embedding,
            *input.high_res_features,
            (coords * scale)[None],
            labels[None],
            np.zeros((1, 1, input_height // 4, input_width // 4), dtype=np.float32),
            np.zeros(1, dtype=np.float32),
        ]
        if self.uses_original_size:
            tensors.append(np.array([height, width], dtype=np.int32))
        return tensors

    def _postprocess(
        self, output: list[np.ndarray], *, original_img: np.ndarray, object_id: int
    ) -> PromptSegmentationResult:
        masks, scores = output
        scores = scores.reshape(-1)
        best = int(np.argmax(scores))
        mask = masks[0, best]
        height, width = original_img.shape[:2]
        if mask.shape != (height, width):
            mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_LINEAR)
        return PromptSegmentationResult(
            original_img=original_img,
            masks=(mask > self.mask_thresh)[None],
            object_ids=np.array([object_id]),
            scores=scores[best : best + 1],
        )


class SAM2(Inferencer):
    """SAM 2.1 prompt segmentation with one-shot and interactive inference."""

    encoder_class = SAM2Encoder
    decoder_class = SAM2Decoder

    def __init__(
        self,
        identifier: str | None = None,
        *,
        encoder_onnx_path: str | None = None,
        decoder_onnx_path: str | None = None,
        mask_thresh: float | None = None,
        device: str = "cpu",
        cuda: bool | None = None,
    ) -> None:
        self.encoder = self.encoder_class(
            identifier, onnx_path=encoder_onnx_path, device=device, cuda=cuda
        )
        self.decoder = self.decoder_class(
            identifier,
            onnx_path=decoder_onnx_path,
            mask_thresh=mask_thresh,
            device=device,
            cuda=cuda,
        )
        self._embedding: SAMEmbeddingResult | None = None
        self.reset_points()

    def __call__(
        self,
        input: str | np.ndarray,
        *,
        points: np.ndarray | None = None,
        point_labels: np.ndarray | None = None,
        box: np.ndarray | tuple[float, float, float, float] | None = None,
    ) -> PromptSegmentationResult:
        embedding = self._preprocess(input)
        return self.decoder(embedding, points=points, point_labels=point_labels, box=box)

    def _preprocess(self, input: str | np.ndarray) -> SAMEmbeddingResult:
        return self.encoder(input)

    def _postprocess(
        self, output: dict[int, PromptSegmentationResult], *, original_img: np.ndarray
    ) -> PromptSegmentationResult:
        results = [result for result in output.values() if len(result.masks)]
        if not results:
            return PromptSegmentationResult.empty(original_img)
        return PromptSegmentationResult(
            original_img=original_img,
            masks=np.concatenate([result.masks for result in results]),
            object_ids=np.concatenate([result.object_ids for result in results]),
            scores=np.concatenate([result.scores for result in results]),
        )

    def set_image(self, input: str | np.ndarray) -> None:
        """Cache an embedding for interactive prompts on this image."""
        self._embedding = self._preprocess(input)
        self.reset_points()

    def reset_points(self) -> None:
        """Clear all interactive prompts and masks."""
        self._points: dict[int, list[tuple[tuple[int, int], bool]]] = {}
        self._boxes: dict[int, tuple[float, float, float, float]] = {}
        self._results: dict[int, PromptSegmentationResult] = {}

    def _get_embedding(self) -> SAMEmbeddingResult:
        if self._embedding is None:
            raise ValueError("Call set_image before adding interactive prompts.")
        return self._embedding

    def get_result(self) -> PromptSegmentationResult:
        """Return the current masks for the interactive image."""
        return self._postprocess(self._results, original_img=self._get_embedding().original_img)

    def _update_prompt(
        self,
        object_id: int,
        points: list[tuple[tuple[int, int], bool]],
        box: tuple[float, float, float, float] | None,
    ) -> PromptSegmentationResult:
        result = self.decoder(
            self._get_embedding(),
            points=np.array([point for point, _ in points], dtype=np.float32).reshape(-1, 2),
            point_labels=np.array([label for _, label in points], dtype=np.float32),
            box=box,
            object_id=object_id,
        )
        self._points[object_id] = points
        if box is None:
            self._boxes.pop(object_id, None)
        else:
            self._boxes[object_id] = box
        self._results[object_id] = result
        return self.get_result()

    def set_point(
        self, point: tuple[int, int], *, is_positive: bool = True, object_id: int = 0
    ) -> PromptSegmentationResult:
        points = [*self._points.get(object_id, []), (point, is_positive)]
        return self._update_prompt(object_id, points, self._boxes.get(object_id))

    def remove_point(
        self, point: tuple[int, int], *, object_id: int = 0
    ) -> PromptSegmentationResult:
        points = self._points.get(object_id, []).copy()
        for index, (coords, _) in enumerate(points):
            if coords == point:
                del points[index]
                break
        return self._update_prompt(object_id, points, self._boxes.get(object_id))

    def set_box(
        self, box: tuple[float, float, float, float], *, object_id: int = 0
    ) -> PromptSegmentationResult:
        return self._update_prompt(object_id, self._points.get(object_id, []), box)

    def remove_box(self, *, object_id: int = 0) -> PromptSegmentationResult:
        return self._update_prompt(object_id, self._points.get(object_id, []), None)
