# 🎯 Milestone 03: YOLOv8 Instance Segmentation

This milestone covers the technical integration, dataset mapping configurations, and programmatic wrappers of the **YOLOv8 Instance Segmentation** feature.

---

## 🆚 1. Instance vs. Semantic Segmentation

While our **U-Net** model performs semantic segmentation (classifying every pixel as either "rooftop" or "background" without distinguishing adjacent buildings), **YOLOv8** executes instance segmentation:
*   **Object Detection**: Identifies individual buildings and yields local bounding boxes.
*   **Pixel Classification**: Generates distinct pixel masks for *each* building instance, allowing spatial analytics to treat neighboring houses as separate structures with unique metrics.

---

## 📁 2. Dataset Configuration & Layout

YOLOv8 expects datasets in a specific multi-directory format accompanied by a YAML descriptor file. In `backend/src/train_yolo.py`, we programmatically manage this structure:

```
dataset/
├── dataset.yaml
├── images/
│   ├── train/                  # Training images
│   └── val/                    # Validation images
└── labels/
    ├── train/                  # Normalized polygon coordinates
    └── val/                    # Normalized polygon coordinates
```

### The YOLO Polygons Format
For instance segmentation, labels are written as plain text files (`.txt`). Each line corresponds to a single building polygon:
```
<class-index> <x1> <y1> <x2> <y2> ... <xn> <yn>
```
*   `<class-index>` is set to `0` (rooftop).
*   `<x>` and `<y>` are vertex coordinates normalized by the image's width and height, respectively, resulting in floats in the interval $[0.0, 1.0]$.

---

## ⚙️ 3. Training Wrapper (`backend/src/train_yolo.py`)

The wrapper uses the official `ultralytics` package to load pre-trained weights and fine-tune them on the custom building dataset.

```python
from ultralytics import YOLO

# Load pre-trained nano segment model to optimize speed and resource usage
model = YOLO('yolov8n-seg.pt')

# Execute fine-tuning training loop
results = model.train(
    data='data/yolo_dataset/dataset.yaml',
    epochs=epochs,
    imgsz=imgsz,
    batch=batch_size,
    device='cpu'  # Or 'cuda' if GPU is available
)
```

During training, YOLOv8 optimizes three loss terms simultaneously:
1.  **Box Loss (CIoU)**: Optimizes the overlap and bounding box aspect ratio.
2.  **Class Loss (BCE)**: Validates object class detection (rooftop vs. background).
3.  **Mask Loss (Proto)**: Optimizes the overlapping shape contour segmentation.
