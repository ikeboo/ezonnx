---
name: create-inferencer
description: Create an inferencer skill that can be used to perform inference tasks with onnx models.
---

### `Inferencer` definition
All Inferencer must follow the same interface shown below, which is defined in the base class `Inferencer`. 


### Basic usage

Sample code of child class of `Inferencer` is shown below. The child class must implement the `__init__` and `forward` methods. The `__init__` method is used to initialize the model, and the `forward` method is used to perform inference.

```python
from ezonnx import SingleWeightModel, MultiWeightModel

# Create instance
# In case of loading the weight(s) from huggingface
model = SingleWeightModel("s") # hf repo is "bukuroo/single-weight-model-onnx" file name is single_weight_model_s.onnx
model = MultiWeightModel("m") # hf repo is "bukuroo/multi-weight-model-onnx" file name is multi_weight_model_m_encoder.onnx, multi_weight_model_m_decoder.onnx

# In case of loading the local weight(s)
model = SingleWeightModel(onnx_path="path/to/your/model.onnx")
# {name}_onnx_path can be a list of onnx paths for MultiWeightModel
model = MultiWeightModel(encoder_onnx_path="path/to/your/encoder.onnx",
                         decoder_onnx_path="path/to/your/decoder.onnx")

# Perform inference
result = model("path/to/your/input.jpg")　# pass path or cv2 image (numpy array)
print(result.boxes, result.scores, result.labels, result.visualized_img) # ObjectDetectionResult
print(result.class_id, result.score, result.logits) # ClassificationResult
```


### Naming rules
The class name, the huggingface repo name and the onnx file name must follow the rules below.

If model name is `DINOv3` and identifier is `s`, repo name should be `DINOv3-ONNX`, repo contains several files, then identified onnx file name should be `dinov3_s.onnx`.
If model has multiple weights, for example, encoder and decoder like SAM3, then the repo name should be `SAM3-ONNX`, repo contains several files, then identified onnx file names should be `SAM3_s_encoder.onnx` and `SAM3_s_decoder.onnx`.

### Methods in the child class of`Inferencer`

- `__init__(self, identifier: str, onnx_path: str = None, **kwargs)`: Initialize the model with
- `__call__(self, input: Union[str, np.ndarray], **kwargs)`: Perform inference on the input image and return a `Result` object.
- `_preprocess(self, input: Union[str, np.ndarray], **kwargs)`: Preprocess the input image and return a preprocessed image.
- `_postprocess(self, output: np.ndarray, **kwargs)`: Postprocess the output of the model and return a `Result` object.

if common preprocessing and postprocessing can be used, ezonnx/ops/preprocess.py and ezonnx/ops/postprocess.py can be used. 


### `Result` definition
All results returned by the inferencer must be of type `Result`, which is defined in the base class `Result`. The attributes of each `Result` class are defined by the model, normally `np.ndarray` if possible, otherwise other types like `float`, `int`, `str`, `list`, `dict`, etc. For example, an object detection model may return a result with attributes like `boxes`, `scores`, and `labels`.
Result class must have at least two attributes normally except for some special cases like classification:
- `original_img`: The original input image, which can be a `np.ndarray` BGR image.
- `visualized_img`: The image with the inference result visualized, which can be a `np.ndarray` BGR image.
