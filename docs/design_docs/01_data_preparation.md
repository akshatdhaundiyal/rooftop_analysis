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
1.  **Spatial Loading**: Satellite imagery is fetched from training folders and processed using OpenCV. Images and masks are paired by filename stem (the extension may differ); any file without a partner is listed by name and the run stops.
2.  **Transcoding Color Space**: remap channels from default BGR layout to standard **RGB** format to align with pre-trained PyTorch weight distributions.
3.  **Binary Annotation thresholding**: Masks are loaded as single-channel grayscale maps and reduced to 0 (background) or 1 (rooftop). Both storage conventions are read: a mask whose maximum value is 1 treats every non-zero pixel as roof (AIRS masks), and any other mask treats values of 128 and above as roof.
4.  **Co-Augmentation Sync**: Performs synchronized spatial rotations, random flips, and affine scalings on both raw satellite views and annotation vectors simultaneously.

---

## 🔬 2. Low-Level Algorithmic & Mathematical Details

### A. Grayscale Mask Normalization & Binarization
To prevent JPEG compression artifacts or color bleeding in annotation masks from corrupting calculations, the mask is thresholded:

$$M_{\text{binary}}(x,y) = \begin{cases} 255 & \text{if } M(x,y) \ge 128 \\ 0 & \text{otherwise} \end{cases}$$

The convention is detected per file, not assumed: a mask whose maximum is 1 is read as 0/1, so AIRS labels are not mistaken for an empty mask. The result is a float array of 0.0 and 1.0.

### B. Albumentations Co-Transform Mathematics
To execute geometric augmentation, pixel modifications must be applied identically to the image and the mask:
*   **Rotation (90 deg)**: Remaps pixel indices $(i, j) \to (j, W - 1 - i)$.
*   **Affine Shifts**: Coordinates are mapped using an affine matrix $A$:
    $$\begin{bmatrix} x' \\ y' \\ 1 \end{bmatrix} = \begin{bmatrix} \cos\theta \cdot s & -\sin\theta \cdot s & t_x \\ \sin\theta \cdot s & \cos\theta \cdot s & t_y \\ 0 & 0 & 1 \end{bmatrix} \begin{bmatrix} x \\ y \\ 1 \end{bmatrix}$$
    *(where $\theta$ is random rotation, $s$ is scale variation, and $t$ is pixel shift).*
*   **Photometric Transforms**: Adds scale noise to brightness/contrast boundaries without affecting structural coordinates:
    $$I_{\text{new}}(x,y) = \alpha \cdot I(x,y) + \beta$$

---

## 🧩 3. Cutting Large Tiles Into Patches (`tile`)

AIRS tiles are 10,000 x 10,000 pixels at 7.5 cm per pixel, far too large to train on directly. `backend/src/tiling.py` cuts them into fixed-size PNG patches:

```bash
uv run src/main.py tile --image_dir data/airs/images --mask_dir data/airs/masks --output_dir data/patches --patch_size 512
```

*   Patches are read window by window with `rasterio`, so a whole tile is never held in memory. Masks are written as 0 and 255.
*   A tile whose size is not a multiple of the patch size loses its ragged edge; the dropped rows and columns are reported.
*   **Split by source tile.** Whole tiles go to `train/` or `val/` (`--val_fraction`, `--seed`), so no source tile contributes to both sets and validation scores are not inflated by neighbouring patches.
*   `--max_empty_fraction` caps the share of kept patches that contain no roof. Several AIRS tiles are almost roof-free, so without a cap training would see mostly background.
*   `patches.json` records, for every patch, its source tile, pixel offset, EPSG code, pixel size and the map coordinates of its top-left corner. `predict` uses it to georeference a patch (milestone 04). Tiles without a georeference still tile, with a null EPSG code.

The output feeds `train-unet --data_dir` and `train-yolo --from_masks` directly.

> [!NOTE]
> The AIRS dataset is listed under a `copyright-authors` licence. Weights trained on it may not be redistributable, so none are shipped in this repository.
