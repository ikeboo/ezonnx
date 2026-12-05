---
name: create-inferencer
description: Create an inferencer skill that can be used to perform inference tasks with onnx models.
---

### `Inferencer` definition
All Inferencer must follow the same interface shown below, which is defined in the base class `Inferencer`. 


### Basic usage

Sample code of child class of `Inferencer` is shown below. The child class must implement the `__init__` and `__call__` methods. The `__init__` method is used to initialize the model, and the `__call__` method is used to perform inference.

```python
from ezonnx import SingleWeightModel, MultiWeightModel

# Load weights from Hugging Face.
# bukuroo/SingleWeightModel-ONNX contains single-weight-model_s.onnx.
model = SingleWeightModel("s")
# bukuroo/MultiWeightModel-ONNX contains multi-weight-model_m_encoder.onnx
# and multi-weight-model_m_decoder.onnx.
model = MultiWeightModel("m")

# Load local weights.
model = SingleWeightModel(onnx_path="path/to/your/model.onnx")
model = MultiWeightModel(
    encoder_onnx_path="path/to/your/encoder.onnx",
    decoder_onnx_path="path/to/your/decoder.onnx",
)

# Perform inference
result = model("path/to/your/input.jpg")　# pass path or cv2 image (numpy array)
print(result.boxes, result.scores, result.labels, result.visualized_img) # ObjectDetectionResult
print(result.class_id, result.score, result.logits) # ClassificationResult
```


### Naming rules

Apply this convention to all ONNX weights published for ezonnx, including existing weights during migration.

```text
Hugging Face repo ID   {owner}/{ModelName}-ONNX
ONNX filename          {model_slug}_{identifier}[_{role}][_{quantization}].onnx
```

- Use the canonical model name for `ModelName`. Use lowercase letters and digits in filename components, with hyphens for word breaks within a component and underscores between components. The square brackets denote optional suffixes.
- Include the settings that select a distinct published weight in `identifier`. Use `default` for a model with a single fixed variant. For example, the RealESRGAN variant `x4plus-128` includes the size because it selects a different ONNX file. DINOv3 image size stays an inference setting because it can vary with the same weights.
- Use `role` for multi-weight models, such as `encoder`, `decoder`, or `vision`. Resolve the public `identifier` to an artifact identifier for each role when weights are shared. For example, PPOCR `v5-server` and `v5-mobile` both use the `v5` classifier.
- Put the quantization suffix last when publishing a quantized variant, for example `_q4` or `_int8`.

| Hugging Face repository name | Example ONNX filenames |
| --- | --- |
| `DINOv3-ONNX` | `dinov3_vits16.onnx`, `dinov3_vits16_q4.onnx` |
| `SAM2-ONNX` | `sam2_tiny_encoder.onnx`, `sam2_tiny_decoder.onnx` |
| `EdgeTAM-ONNX` | `edgetam_default_encoder.onnx`, `edgetam_default_decoder.onnx` |
| `PPOCR-ONNX` | `ppocr_v5-server_det.onnx`, `ppocr_v5-server_rec.onnx`, `ppocr_v5_cls.onnx` |
| `SigLIP2-ONNX` | `siglip2_base-patch16-256_vision.onnx`, `siglip2_base-patch16-256_text.onnx` |
| `RealESRGAN-ONNX` | `realesrgan_x4plus-128.onnx` |
| `RAP-ONNX` | `rap_default_flow.onnx`, `rap_default_spinnet.onnx` |

Declare required companion assets alongside the weights, including OCR dictionaries, tokenizer files, and ONNX external data. Preserve the filenames and directory structure expected by their loaders. When renaming an ONNX external data file, update the location referenced by the ONNX model.

### Parameters in the child class of`Inferencer`
- `identifier` selects a published model variant on Hugging Face. Allow it to be omitted when the caller supplies all required local assets.
- Use `onnx_path` for a single local ONNX file and `{role}_onnx_path` for each role in a multi-weight model. Accept arbitrary filenames for caller-supplied local files. Accept a list of paths only when a single role requires multiple ONNX files.
- Expose local paths for required companion assets, such as `dict_path` or `tokenizer_path`, so a caller can load a full local model bundle.

### Methods in the child class of`Inferencer`

- For a single-weight model that supports both sources, use `__init__(self, identifier: str | None = None, *, onnx_path: str | None = None, **kwargs)`. Resolve the selected model assets and initialize inference.
- `__call__(self, input: Union[str, np.ndarray], **kwargs)`: Perform inference on the input image and return a `Result` object.
- `_preprocess(self, input: Union[str, np.ndarray], **kwargs)`: Preprocess the input image and return a preprocessed image.
- `_postprocess(self, output: np.ndarray, **kwargs)`: Postprocess the output of the model and return a `Result` object.

if common preprocessing and postprocessing can be used, ezonnx/ops/preprocess.py and ezonnx/ops/postprocess.py can be used. 


### `Result` definition
All results returned by the inferencer must be of type `Result`, which is defined in the base class `Result`. The attributes of each `Result` class are defined by the model, normally `np.ndarray` if possible, otherwise other types like `float`, `int`, `str`, `list`, `dict`, etc. For example, an object detection model may return a result with attributes like `boxes`, `scores`, and `labels`.
Result class must have at least two attributes normally except for some special cases like classification:
- `original_img`: The original input image, which can be a `np.ndarray` BGR image.
- `visualized_img`: The image with the inference result visualized, which can be a `np.ndarray` BGR image.

### Update or Create the notebook
For new inferencers, add a sample code to the notebook.
If new type of inferencer, create a new one, else add the sample code to the existing notebook. The notebook should be placed in the `examples` folder and named after the task, e.g., `examples/ocr.ipynb`, `examples/image_classification.ipynb`, etc. The notebook should include a brief description of the model.

### Update the README.md
Add the new inferencer to the `Models & Sample Notebooks` table in the README.md
Don't add a samle code to the README.md, only add the model name and the link to the notebook. The notebook should contain the sample code for the inferencer.