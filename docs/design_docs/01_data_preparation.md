# 🌲 Milestone 01: Spatial Data Loading & Preparation

This milestone covers the technical architecture, logical steps, and mathematical specifications of the **Spatial Data Loading and Preparation** pipeline.

---

## 🌊 1. High-Level Logical Pipeline

The data loader (`backend/src/models/dataset.py`) converts raw visual files from disk into batched tensors prepared for optimization passes.

```
[ Raw Satellite Image ] ──> [ Transcode to RGB Color ] ─────┐
                                                            ├─> [ Batch Tensor [B, 3, H, W] ]
[ Annotations Mask ] ─────> [ Threshold Binary (0 or 255) ] ┘
```

### Core Pipeline Stages:
1.  **Spatial Loading**: Satellite imagery is fetched from training folders and processed using OpenCV.
2.  **Transcoding Color Space**: remap channels from default BGR layout to standard **RGB** format to align with pre-trained PyTorch weight distributions.
3.  **Binary Annotation thresholding**: Masks are loaded as single-channel grayscale maps and thresholded to force sharp, unambiguous building boundaries.
4.  **Co-Augmentation Sync**: Performs synchronized spatial rotations, random flips, and affine scalings on both raw satellite views and annotation vectors simultaneously.

---

## 🔬 2. Low-Level Algorithmic & Mathematical Details

### A. Grayscale Mask Normalization & Binarization
To prevent JPEG compression artifacts or color bleeding in annotation masks from corrupting calculations, the mask is thresholded:

$$M_{\text{binary}}(x,y) = \begin{cases} 255 & \text{if } M(x,y) \ge 128 \\ 0 & \text{otherwise} \end{cases}$$

Once thresholded, the array is divided by $255.0$ to normalize pixels to the float interval $[0.0, 1.0]$.

### B. Albumentations Co-Transform Mathematics
To execute geometric augmentation, pixel modifications must be applied identically to the image and the mask:
*   **Rotation (90 deg)**: Remaps pixel indices $(i, j) \to (j, W - 1 - i)$.
*   **Affine Shifts**: Coordinates are mapped using an affine matrix $A$:
    $$\begin{bmatrix} x' \\ y' \\ 1 \end{bmatrix} = \begin{bmatrix} \cos\theta \cdot s & -\sin\theta \cdot s & t_x \\ \sin\theta \cdot s & \cos\theta \cdot s & t_y \\ 0 & 0 & 1 \end{bmatrix} \begin{bmatrix} x \\ y \\ 1 \end{bmatrix}$$
    *(where $\theta$ is random rotation, $s$ is scale variation, and $t$ is pixel shift).*
*   **Photometric Transforms**: Adds scale noise to brightness/contrast boundaries without affecting structural coordinates:
    $$I_{\text{new}}(x,y) = \alpha \cdot I(x,y) + \beta$$
