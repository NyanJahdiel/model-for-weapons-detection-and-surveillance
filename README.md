# model-for-weapons-detection-and-surveillance
Real-time surveillance system leveraging YOLO and custom trained deep learning models to detect threats. Threats limited to Guns, Knives and masked individuals.

A real-time, cost-effective AI surveillance system that detects security threats — including **firearms**, **knives**, and **face masks** — using custom-trained YOLOv8 and YOLOv11 models deployed on edge hardware (Raspberry Pi + ESP32-CAM).

---

## Overview

Nigeria's security landscape faces escalating challenges including armed robbery and violent crime. Existing AI surveillance solutions are often too expensive or dependent on high-bandwidth infrastructure, limiting adoption in resource-constrained environments.

This project addresses that gap by building a lightweight, affordable surveillance system that runs object detection on edge devices — no cloud dependency required. The system captures live video via an ESP32-CAM, processes frames on a Raspberry Pi, and triggers alerts when threats are detected.

---

## Features

- Real-time detection of **guns**, **knives**, and **face masks**
- Runs on low-cost edge hardware (Raspberry Pi + ESP32-CAM)
- Two trained model variants: **YOLOv8n** (speed-focused) and **YOLOv11s** (accuracy-focused)
- Email and local alarm alert system
- No cloud dependency — all processing is done on-device
- Confidence threshold filtering to reduce false positives

---

## Tech Stack

| Component | Technology |
|---|---|
| Object Detection | YOLOv8n, YOLOv11s (Ultralytics) |
| Language | Python 3 |
| Computer Vision | OpenCV |
| ML Framework | TensorFlow Lite / Ultralytics |
| Hardware | Raspberry Pi, ESP32-CAM |
| Data Processing | Pandas, Matplotlib, NumPy |
| Model Export | ONNX |

---

## Model Performance

### Training Iteration 1 — YOLOv8n (Nano)

Trained on **9,433 images** across 3 classes over **50 epochs**.

| Metric | Value |
|---|---|
| Precision | ~0.95 |
| Recall | ~0.85 |
| mAP@0.5 | ~0.90 |
| mAP@0.5:0.95 | ~0.55 |
| Real-world Accuracy | 62.73% |

**Class-level mAP@0.5:**
- Masks: 0.995
- Knives: 0.987
- Guns: 0.945

### Training Iteration 2 — YOLOv11s

Dataset expanded to **~10,800 images** with improved class balance. Trained over **40 epochs** to reduce overfitting.

| Metric | Value |
|---|---|
| Precision | ~0.93 |
| Recall | ~0.92 |
| mAP@0.5 | ~0.965 |
| mAP@0.5:0.95 | ~0.64 |
| Real-world Accuracy | 77.93% |

**Class-level mAP@0.5:**
- Guns: 0.969
- Knives: 0.964
- Masks: 0.962

> The second iteration showed significant improvement, particularly in mask detection, and reduced false positives from 36 to just 8 on the same 300-image test set.

Precision, recall and mAP are measured on the held-out validation set (see Dataset below).

---

## Dataset

- ~10,800 labeled images across 3 classes: `knives`, `guns`, `masks`
- Images sourced from open online repositories, cinematic content, and real-life recordings
- All annotations manually labeled with bounding boxes
- Label format (YOLO): `class_id x_center y_center width height`
- Split 80/20 into a training set (`images/`) and a separate validation set (`validation/images/`)

The dataset is not included in this repository due to size. Images were annotated using standard YOLO labeling tools.

---

## Project Structure

```
├── evaluation_metrics/
│   ├── training_1/           # Evaluation metrics for the first training run
│   └── training_2/           # Evaluation metrics for the second training run
├── sample_detection_results/ # Sample images and a demo video passed through the model
├── weights/
│   ├── training_1.pt         # First model (iteration 1)
│   └── training_2.pt         # Second model (iteration 2, best)
├── train.py                  # Main training script
├── resume_training.py        # Resume interrupted training
├── detect_webcam.py          # Real-time webcam detection
├── detect_video.py           # Run detection on a video file
├── detect_image.py           # Run detection on images
├── config.yaml               # Dataset configuration file
└── README.md
```

---

## Getting Started

### Prerequisites

```bash
pip install ultralytics opencv-python pandas matplotlib numpy
```

### Training the Model

```python
from ultralytics import YOLO

model = YOLO('yolo11s.pt')
model.train(
    data='config.yaml',
    epochs=40,
    imgsz=640,
    batch=16
)
```

### Real-Time Detection (Webcam)

```python
from ultralytics import YOLO
import cv2

model = YOLO('weights/training_2.pt')
cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 640)

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break
    results = model(frame)
    annotated_frame = results[0].plot()
    cv2.imshow("Surveillance Detection", annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord('E'):
        break

cap.release()
cv2.destroyAllWindows()
```

### Dataset Config (`config.yaml`)

```yaml
path: /path/to/dataset
train: images              # 80% of images, for training
val: validation/images     # 20% held out for validation

names:
  0: knives
  1: guns
  2: masks
```

---

## Hardware Setup

The system integrates two hardware components:

**ESP32-CAM** — handles real-time video capture and streams it over Wi-Fi to the Raspberry Pi.

**Raspberry Pi** — serves as the central processing hub. It receives the video stream, runs the YOLO model for inference, and triggers alerts when threats are detected.

Both devices must be connected to the same local network. The ESP32-CAM's IP address is used by the Raspberry Pi to pull the video stream via OpenCV.

---

## Limitations

- Detection accuracy drops under poor lighting, motion blur, or low video resolution
- CPU-only training was significantly slower (41–61 hours per iteration); a GPU would reduce this substantially
- The system is currently optimized for close-to-medium range detection; performance may vary at long distances

---

## Future Work

- Test on additional edge hardware (e.g., Jetson Nano) for faster inference
- Expand dataset with more diverse real-world environments (outdoor, nighttime)
- Add multi-camera support for wider area coverage
- Explore model quantization for further optimization on constrained hardware

---

## Author

**Nyan Jahdiel K.**

---

## References

Key references that informed this project:

- Redmon & Farhadi (2018) — YOLOv3
- Bochkovskiy et al. (2020) — YOLOv4
- Ultralytics (2023) — YOLOv8
- Narejo et al. (2021) — Weapon detection using YOLO for smart surveillance
- Shi et al. (2016) — Edge computing: Vision and challenges
