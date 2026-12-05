import numpy as np
from typing import Optional
from ..core.inferencer import Inferencer
from ..data_classes.feature_extraction import FeatureExtractionResult
from ..ops.preprocess import image_from_path, standard_preprocess


class DINOv2(Inferencer):
    """DINOv2 ONNX model for image feature extraction.

    Args:
        identifier (str): model identifier type, e.g., "small", "base", "large", "giant".
        quantize (Optional[str]): Quantization type, e.g., "q4", "int8","fp16". Default is None.
        size (int): Input image size for the model. Default is 384. must be a multiple of 16.
        patch (int): Patch size used in the model. Default is 16.

    Examples:
        ::

            from ezonnx import DINOv2
            dino = DINOv2("small", size=1024)
            result = dino("image.jpg")
            print(result.patch_tokens.shape)  # (N, D) D depends on the model
            print(result.class_token.shape)  # (D,)
            print(result.pca_img_rgb.shape)  # (H, W, 3)
            print(result.pca_img_gray.shape)  # (H, W)
    """

    def __init__(
        self,
        identifier: str | None = None,
        *,
        onnx_path: str | None = None,
        quantize: Optional[str] = None,
        size: int = 384,
        patch: int = 14,
        device: str = "cpu",
        cuda: bool | None = None,
    ) -> None:
        if size <= 0 or size % 16 != 0:
            raise ValueError(f"Input size must be a multiple of 16. Given size: {size}.")
        if onnx_path is None:
            identifier = "small" if identifier is None else identifier
            self._check_identifier(identifier, ("small", "base", "large", "giant"))
            self._check_quantize(quantize, (None, "q4", "int8", "fp16"))

            if quantize is None:
                filename = f"dinov2_{identifier}.onnx"
                if identifier == "giant":
                    self.sess = self._download_and_compile(
                        "bukuroo/DINOv2-ONNX",
                        f"giant/{filename}",
                        data="giant/model.onnx_data",
                        device=device, cuda=cuda,
                    )
                else:
                    self.sess = self._download_and_compile(
                        "bukuroo/DINOv2-ONNX", filename, device=device, cuda=cuda
                    )
            else:
                repo_id = f"onnx-community/dinov2-with-registers-{identifier}"
                self.sess = self._download_and_compile(
                    repo_id, "onnx/model.onnx", quantize, device=device, cuda=cuda
                )
        else:
            self.sess = self._compile_from_path(onnx_path, device=device, cuda=cuda)
        self.input_name = self.sess.get_inputs()[0].name
        self.size = size
        self.patch = patch

    def __call__(self, input: str | np.ndarray) -> FeatureExtractionResult:
        """Run inference on the input image.

        Args:
            image (Union[str, np.ndarray]): Input image path or image array.

        Returns:
            FeatureExtractionResult: Inference result containing class and patch tokens.
        """

        image = image_from_path(input)
        tensor = self._preprocess(image)
        outputs = self.sess.run(None, {self.input_name: tensor})
        return self._postprocess(outputs, original_img=image)

    def _preprocess(self, input: str | np.ndarray) -> np.ndarray:
        """Preprocess the input image for the model.

        Args:
            image (np.ndarray): Input image array.

        Returns:
            np.ndarray: Preprocessed image tensor in shape (1, 3, H, W).
        """
        image = image_from_path(input)

        return standard_preprocess(image, (self.size, self.size))

    def _postprocess(
        self,
        output: list[np.ndarray],
        *,
        original_img: np.ndarray,
    ) -> FeatureExtractionResult:
        patch_tokens = output[0][0][5:]  # Skip the first 5 tokens (class token and register tokens)
        class_token = output[0][0][0]
        feature_map, cls_token = patch_tokens, class_token
        return FeatureExtractionResult(
            size=self.size,
            patch=self.patch,
            original_img=original_img,
            patch_tokens=feature_map,
            class_token=cls_token,
        )
