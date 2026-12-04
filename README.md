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
    - GazeDetector (Open Model Zoo, Qualcomm EyeGaze, or PINTO)
- [Depth estimation](examples/image_processing.ipynb)
    - DepthAnythingV2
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

Ready-to-use sample code for image classification and object detection.

```python
from ezonnx import DINOv2,DINOv3,visualize_images

img_path = "images/cat.jpg"

dinov3 = DINOv3("vits16", size=768)
dinov2 = DINOv2("small", size=768)

out_v3 = dinov3(img_path)
out_v2 = dinov2(img_path)

visualize_images(["Original image","DINOv3 PCA","DINOv2 PCA"],
                [out_v3.original_img[...,::-1],out_v3.visualized_img, out_v2.visualized_img])
```
<img src=./assets/quickstart.jpg  width=800/> 

GazeDetector estimates per-face gaze and an approximate camera-facing flag:

```python
from ezonnx import GazeDetector

# Select "default", "qualcomm-eyegaze" or "pinto".
result = GazeDetector("pinto", camera_angle_threshold_deg=15)("examples/images/face.jpg")
print(result.gaze_vectors, result.looking_at_camera)
```

`GazeResult.valid` is false for closed, missing, or unusable eyes. The
camera-facing flag uses a configurable angular tolerance, not a calibrated
confidence score. The default gaze model and the shared head-pose, landmarks,
and eye-state models are available from
[bukuroo/GazeDetector-ONNX](https://huggingface.co/bukuroo/GazeDetector-ONNX).
The Qualcomm variant automatically downloads and caches the official FP32 ONNX
bundle linked by [qualcomm/EyeGaze](https://huggingface.co/qualcomm/EyeGaze).
For a local Qualcomm model, pass `gaze_onnx_path` and keep `eyegaze.data` beside
the original ONNX file. The `pinto` variant estimates gaze from a single
crop centered between both eyes. It downloads and caches the ~185 MiB
`gaze_Nx3x160x160.onnx` model from the
[PINTO0309 release](https://github.com/PINTO0309/screen-eye-tracking/releases/tag/onnx)
or accepts a local `gaze_onnx_path`. It reuses YuNet and the shared Open Model Zoo
models; desktop overlay, screen coordinates and calibration are not included.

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
