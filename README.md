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

| Task | Models | Sample notebook |
| --- | --- | --- |
| OCR | PPOCRv5 | [OCR](examples/ocr.ipynb) |
| Image classification | ImageClassifier (ConvNeXt, ViT, EfficientNetV2, CoAtNet, and others)<br>SigLIP2 (zero-shot classification) | [Image classification](examples/image_classification.ipynb) |
| Object detection | YOLO26<br>YOLO11<br>YOLOv8<br>YOLO-OBB (v8, v11)<br>RF-DETR<br>D-FINE<br>RTMDet (person detection) | [Object detection](examples/object_detection.ipynb) |
| Segmentation | SAM2.1<br>EdgeTAM (SAM2 for mobile)<br>YOLOv8-seg<br>YOLO11-seg<br>YOLO26-seg<br>RF-DETR Seg | [Segmentation](examples/segmentation.ipynb) |
| Feature extraction | DINOv2<br>DINOv3<br>SigLIP2 | [Feature extraction](examples/feature_extraction.ipynb) |
| Person pose estimation | DWPose (whole body)<br>RTMPose (17 keypoints and whole body)<br>ViTPose+ (17 keypoints)<br>RTMO (multi-person pose estimation)<br>RTMW (whole body)<br>MotionBERT 3D (3D pose estimation) | [Object detection](examples/object_detection.ipynb) |
| Face recognition | YuNet (face and landmark detection) | [Face recognition](examples/face_recognition.ipynb) |
| Gaze estimation | GazeDetector (Open Model Zoo, Qualcomm EyeGaze, or PINTO) | [Gaze estimation](examples/gaze_estimation.ipynb) |
| Depth estimation | DepthAnythingV2<br>ZipDepth (FP32) | [Image processing](examples/image_processing.ipynb) |
| Background removal | RMBG1.4<br>ORMBG | [Image processing](examples/image_processing.ipynb) |
| Image inpainting | LaMa | [Image processing](examples/image_processing.ipynb) |
| Optical flow | NeuFlowV2 | [Image processing](examples/image_processing.ipynb) |
| Super resolution | Real-ESRGAN | [Image processing](examples/image_processing.ipynb) |
| Image matching | ALIKED LightGlue | [Image matching](examples/image_matching.ipynb) |
| Point cloud registration | RAP | [Point cloud registration](examples/point_cloud_registration.ipynb) |

---

## 🛠️ Setup
Install with pip
```sh
pip install git+https://github.com/ikeboo/ezonnx.git
```

All inferencers default to `device="cpu"`. To use WebGPU, install the
`webgpu` extra on Python 3.11 or later.

```sh
pip install "ezonnx[webgpu] @ git+https://github.com/ikeboo/ezonnx.git"
```

---

## ⚡ Quick Start

Pass an image path or a NumPy BGR image as the first input. For published
weights, the first constructor argument is the variant `identifier`.
Use `onnx_path` for a local model and role-specific paths for a local bundle.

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

GazeDetector estimates a gaze direction for each detected face and checks
whether it falls within an angular threshold of the camera.

```python
from ezonnx import GazeDetector

# Select "default", "qualcomm-eyegaze" or "pinto".
result = GazeDetector("pinto", camera_angle_threshold_deg=15)("examples/images/face.jpg")
print(result.gaze_vectors, result.looking_at_camera)
```

Check `GazeResult.valid` before using a gaze estimate. Closed, missing, or
unusable eyes yield an invalid estimate. The default gaze weights and shared
head-pose, landmarks, and eye-state weights are available from
[bukuroo/GazeDetector-ONNX](https://huggingface.co/bukuroo/GazeDetector-ONNX).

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
