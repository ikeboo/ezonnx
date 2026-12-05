# EZONNX
Python library to handle state-of-the-arts models with simple and unified API.  
Runs with onnxruntime, no pytorch and no tensorflow are required.

<div align="center"><img src=./assets/top.jpg  width=640/> </div>
<br>

🤗 **Simple and unified API**  

```python
from ezonnx import DINOv3

model = DINOv3('vits16',size=768) # download & create model
res = model("image.jpg")          # inference

# Access output data
print(res.visualized_img)         # visualized image
print(res.class_token, res.patch_tokens)
```

## 📦 Models & Sample Notebooks
- [OCR](examples/ocr.ipynb)
    - PPOCRv5
- [Image classification](examples/image_classification.ipynb)  
    - ImageClassifier(ConvNeXt,ViT,EfficientNetV2,CoAtNet and others.)
    - SigLIP2  (zero-shot classification)
- [Object detection](examples/object_detection.ipynb)
    - YOLO26, YOLO11, YOLOv8
    - YOLO-OBB (v8,11)
    - RF-DETR
    - D-FINE
    - RTMDet (Person detection)
- [Segmentation](examples/segmentation.ipynb)
    - SAM2.1
    - EdgeTAM (SAM2 for mobile)
    - YOLOv8-seg,YOLO11-seg,YOLO26-seg
    - RF-DETR Seg
- [Feature extraction](examples/feature_extraction.ipynb)
    - DINOv2, DINOv3
    - SigLIP2
- [Person pose estimation](examples/object_detection.ipynb)
    - DWPose (whole body)
    - RTMPose (17pts and whole body)
    - ViTPose+ (17pt)
    - RTMO (multi person pose estimation)
    - RTMW (whole body)
    - MotionBERT 3d (3d pose estimation)
- [Face recognition](examples/face_recognition.ipynb)
    - YuNet (face and landmark detection)
- [Gaze estimation](examples/gaze_estimation.ipynb)
    - GazeDetector (YuNet + Open Model Zoo)
- [Depth estimation](examples/image_processing.ipynb)
    - DepthAnythingV2
    - [ZipDepth (FP32)](examples/image_processing.ipynb)
- [Background removal](examples/image_processing.ipynb)
    - RMBG1.4
    - ORMBG
- [Image inpainting](examples/image_processing.ipynb)
    - LaMa
- [Optical flow](examples/image_processing.ipynb)
    - NeuFlowV2
- [Super resolution](examples/image_processing.ipynb)
    - Real-ESRGAN
- [Image matching](examples/image_matching.ipynb)
    - ALIKED LightGlue
- [Point Cloud Registration](examples/point_cloud_registration.ipynb)
    - RAP
---

## 🛠️ Setup
Install with pip
```sh
pip install git+https://github.com/ikeboo/ezonnx.git
```

---

## ⚡ Quick Start

Pass an image path or a NumPy BGR image as the first input. For published
weights, the first constructor argument is the variant `identifier`.
Use `onnx_path` for a local model and role-specific paths for a local bundle.

```python
from ezonnx import DINOv3, SAM2, YOLO

features = DINOv3("vits16", size=768)("examples/images/cat.jpg")

detector = YOLO(onnx_path="weights/detector.onnx", conf_thresh=0.25)
detections = detector(input="examples/images/surf.jpg")
print(detections.boxes, detections.labels, detections.scores)

segmenter = SAM2(
    encoder_onnx_path="weights/encoder.onnx",
    decoder_onnx_path="weights/decoder.onnx",
)
segmentation = segmenter("examples/images/cat.jpg", box=(30, 40, 250, 250))
print(segmentation.masks.shape, segmentation.object_ids)
```

Additional inference inputs are keyword-only. Use `target=` for image pairs,
`mask=` for inpainting, `texts=` for zero-shot classification, and `boxes=`
to supply person boxes to a top-down pose model. For a fully local OCR bundle,
pass `det_onnx_path`, `rec_onnx_path`, `cls_onnx_path`, and `dict_path`.
A local SigLIP2 bundle uses `vision_onnx_path`, `text_onnx_path`, and a
`tokenizer_path` directory. Supply `size=` for a dynamic local vision graph.

Every inferencer returns a `Result`. Image visualizations use BGR, and
`visualize_images` accepts them directly. Detection labels are integer class
IDs. Axis-aligned boxes use `(x1, y1, x2, y2)` in original-image pixels.
Pose results expose `keypoints` and `keypoint_scores`. Classification exposes
`class_id`, `score`, and `logits`. Image processing exposes `processed_img`,
with a `mask` when available. Optical flow reports displacement from the input
to the target in original-image pixels.

Published variants that differ by fixed input size include that size in the
identifier, for example `RealESRGAN("x4plus-128")` and
`ALIKED("16rot-top1k-640")`. Use `MotionBERT3D("27")` for the 27-frame weights.
For local ONNX files with external tensor data, keep the companion files at
the relative paths referenced by the ONNX graph.

```python
from ezonnx import DINOv2, DINOv3, visualize_images

image = "examples/images/cat.jpg"
v3 = DINOv3("vits16", size=768)(image)
v2 = DINOv2("small", size=768)(image)

visualize_images(
    ["Original image", "DINOv3 PCA", "DINOv2 PCA"],
    [v3.original_img, v3.visualized_img, v2.visualized_img],
)
```
<img src=./assets/quickstart.jpg  width=800/> 

GazeDetector estimates per-face gaze and an approximate camera-facing flag:

```python
from ezonnx import GazeDetector

result = GazeDetector(camera_angle_threshold_deg=15)("examples/images/face.jpg")
print(result.gaze_vectors, result.looking_at_camera)
```

`GazeResult.valid` is false for closed, missing, or unusable eyes. The
camera-facing flag uses a configurable angular tolerance, not a calibrated
confidence score. The four auxiliary weights are available from
[bukuroo/GazeDetector-ONNX](https://huggingface.co/bukuroo/GazeDetector-ONNX).
ZipDepth and DepthAnythingV2 both return a `DepthResult` with relative inverse depth at the original image resolution:

```python
from ezonnx import ZipDepth

model = ZipDepth(size=384)  # or ZipDepth(onnx_path="zipdepth_default.onnx")
result = model("examples/images/office.jpg")
print(result.inverse_depth.shape)  # Original image height and width; larger means nearer
# result.normalized_inverse_depth: per-image normalized float map [0, 1]
# result.visualized_img: uint8 BGR visualization with the Plasma colormap
```

The default FP32 weights are fetched from [bukuroo/ZipDepth-ONNX](https://huggingface.co/bukuroo/ZipDepth-ONNX). This is a mirror of [Jens Duttke’s FP32 export](https://huggingface.co/Jens-Duttke/ZipDepth-ONNX).

Find more notebook samples in the [examples/](examples/) folder.

---

## 📚 Examples

- [Image Classification](examples/image_classification.ipynb)
- [Feature Extraction](examples/feature_extraction.ipynb)
- [Object Detection](examples/object_detection.ipynb)
- [Image Processing](examples/image_processing.ipynb)
- [Segmentation](examples/segmentation.ipynb)
- [OCR](examples/ocr.ipynb)
- [Image Matching](examples/image_matching.ipynb)

---

## 📝 License

MIT License. See [LICENSE](LICENSE) for details.

---


## 🙏 Acknowledgements  

Special thanks to Hugging Face and the developers of each AI model integrated in EZONNX. Their open-source contributions and innovative research make it possible to provide powerful, easy-to-use tools for the community.
