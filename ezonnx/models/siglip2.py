from math import isqrt

import numpy as np
from scipy.special import expit
from transformers import AutoTokenizer

from ..core.inferencer import Inferencer
from ..data_classes.zeroshot_classification import ZeroshotClassificationResult
from ..ops.preprocess import image_from_path, standard_preprocess


_PUBLISHED_VARIANTS = {
    "base-patch16-224",
    "base-patch16-256",
    "base-patch16-384",
    "base-patch16-512",
    "base-patch32-256",
    "giant-opt-patch16-256",
    "giant-opt-patch16-384",
    "large-patch16-256",
    "large-patch16-384",
    "large-patch16-512",
    "so400m-patch14-224",
    "so400m-patch14-384",
    "so400m-patch16-256",
    "so400m-patch16-384",
    "so400m-patch16-512",
}


class SigLIP2(Inferencer):
    """Zero-shot image classification against a set of candidate texts."""

    def __init__(
        self,
        identifier: str | None = None,
        *,
        vision_onnx_path: str | None = None,
        text_onnx_path: str | None = None,
        tokenizer_path: str | None = None,
        size: int | None = None,
        quantize: str | None = None,
        device: str = "cpu",
        cuda: bool | None = None,
    ) -> None:
        identifier = "base-patch16-256" if identifier is None else identifier
        use_published = quantize is None and identifier in _PUBLISHED_VARIANTS
        repo_id = (
            "bukuroo/SigLIP2-ONNX" if use_published else f"onnx-community/siglip2-{identifier}-ONNX"
        )

        def load(role, onnx_path):
            if onnx_path is not None:
                return self._compile_from_path(
                    onnx_path, device=device, cuda=cuda, submodel_name=role
                )
            if use_published:
                has_data = (
                    not identifier.startswith("base-")
                    if role == "text"
                    else identifier.startswith("giant-opt-")
                )
                return self._download_and_compile(
                    repo_id,
                    f"{identifier}/siglip2_{identifier}_{role}.onnx",
                    data=f"{identifier}/{role}_model.onnx_data" if has_data else False,
                    device=device,
                    cuda=cuda,
                    submodel_name=role,
                )
            return self._download_and_compile(
                repo_id,
                f"onnx/{role}_model.onnx",
                quantize,
                device=device,
                cuda=cuda,
                submodel_name=role,
            )

        self.vision_sess = load("vision", vision_onnx_path)
        self.text_sess = load("text", text_onnx_path)
        if tokenizer_path is not None:
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
        elif use_published:
            self.tokenizer = AutoTokenizer.from_pretrained(repo_id, subfolder=identifier)
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(repo_id)

        vision_input = self.vision_sess.get_inputs()[0]
        self.vision_input_name = vision_input.name
        self.text_input_names = {value.name for value in self.text_sess.get_inputs()}
        if size is None and vision_onnx_path is None:
            size = int(identifier.rsplit("-", 1)[1])
        if size is None:
            height, width = vision_input.shape[-2:]
            if isinstance(height, int) and height == width:
                size = height
            else:
                raise ValueError(
                    "Specify size for an ONNX vision model with dynamic input dimensions."
                )
        self.size = size

    def __call__(
        self, input: str | np.ndarray, *, texts: list[str] | str
    ) -> ZeroshotClassificationResult:
        image = image_from_path(input)
        texts = [texts] if isinstance(texts, str) else list(texts)
        if not texts:
            raise ValueError("Provide at least one candidate text.")
        image_tensor, text_inputs = self._preprocess(image, texts=texts)
        vision = self.vision_sess.run(None, {self.vision_input_name: image_tensor})
        text = self.text_sess.run(None, text_inputs)
        return self._postprocess((vision, text), original_img=image, texts=texts)

    def _preprocess(
        self, input: str | np.ndarray, *, texts: list[str]
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        tensor = standard_preprocess(
            image_from_path(input),
            (self.size, self.size),
            mean=(0.5, 0.5, 0.5),
            std=(0.5, 0.5, 0.5),
        )
        tokens = self.tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=64,
            return_attention_mask=True,
            return_tensors="np",
        )
        return tensor, {name: tokens[name] for name in self.text_input_names}

    def _postprocess(
        self,
        output: tuple[list[np.ndarray], list[np.ndarray]],
        *,
        original_img: np.ndarray,
        texts: list[str],
    ) -> ZeroshotClassificationResult:
        (patch_tokens, image_features), (text_tokens, text_features) = output
        image_features = image_features[0]
        patch_tokens = patch_tokens[0]
        image_norm = max(np.linalg.norm(image_features), 1e-12)
        text_norms = np.maximum(np.linalg.norm(text_features, axis=1), 1e-12)
        logits = (text_features @ image_features) / (image_norm * text_norms)
        scores = expit(logits)
        scores /= scores.sum()
        return ZeroshotClassificationResult(
            original_img=original_img,
            size=self.size,
            patch=self.size // isqrt(len(patch_tokens)),
            patch_tokens=patch_tokens,
            class_token=image_features,
            scores=scores,
            logits=logits,
            texts=texts,
            text_tokens=text_tokens,
            text_features=text_features,
        )
