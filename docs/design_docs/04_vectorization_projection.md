# 📐 Milestone 04: Spatial Vectorization & CRS Projection

This milestone covers the technical architecture, mathematical formulations, and logical steps of the **Spatial Vectorization and Coordinate Reference System (CRS) Projection** pipeline.

---

## 🌊 1. Boundary Vectorization Pipeline

The vectorization process (`backend/src/vectorize.py`, driven by `backend/src/inference.py`) converts raw pixel-level matrices output by deep learning models into structured vector polygons.

```mermaid
flowchart LR
    ProbMap["Probability Map [0.0, 1.0]"] --> Threshold["Binary Thresholding (0 or 255)"]
    Threshold --> Contours["Suzuki-Abe Contour Tracing"]
    Contours --> Simplify["Ramer-Douglas-Peucker (RDP)"]
    Simplify --> Polygons["Vector Polygons"]
```

### Steps:
1.  **Binary Thresholding**: Thresholds the raw model probability tensor $P(x,y) \in [0.0, 1.0]$ with a slider limit (default: $0.5$) to generate a binary uint8 mask where building pixels are $255$ and background pixels are $0$.
2.  **Suzuki-Abe Contour Tracing**: Uses OpenCV's `cv2.findContours` to retrieve outer borders (`cv2.RETR_EXTERNAL`) and compress horizontal, vertical, and diagonal segments (`cv2.CHAIN_APPROX_SIMPLE`) to reduce coordinate arrays.
3.  **Ramer-Douglas-Peucker (RDP) Simplification**: Simplifies and smooths traced contours to eliminate pixel-level sensor noise and output straight lines matching clean building geometry. The tolerance is a fraction of each contour's perimeter (`--simplify`, default 0.01); 0 keeps every traced vertex. Contours with an area below `--min_area` square pixels (default 50) are dropped.
4.  **Confidence**: Every roof carries a confidence computed from the model output: for the U-Net, the mean predicted probability inside the simplified outline; for YOLO, the instance score the model returns.

---

## 🧮 2. Mathematical Details & Algorithmic Loops

### A. Ramer-Douglas-Peucker (RDP) Distance Mathematical Simplification
1.  Given a curve $C = [p_1, p_2, \dots, p_n]$, find the vertex $p_k$ at the maximum perpendicular distance $d_{\max}$ from the line segment $\overline{p_1 p_n}$.
2.  The perpendicular distance $d$ of point $(x_0, y_0)$ from line passing through $(x_1, y_1)$ and $(x_2, y_2)$ is:
    $$d = \frac{|(y_2 - y_1)x_0 - (x_2 - x_1)y_0 + x_2 y_1 - y_2 x_1|}{\sqrt{(y_2 - y_1)^2 + (x_2 - x_1)^2}}$$
3.  If $d_{\max} > \epsilon$ (tolerance), recursively split the curve at $p_k$.
4.  If $d_{\max} \le \epsilon$, discard all intermediate vertices, leaving only straight, clean building outlines.

### B. Geographic CRS Coordinate Projection Transforms
Using a top-left geographic anchor point $(\lambda_0, \phi_0)$ and spatial GSD scale factors $(\Delta_x, \Delta_y)$ (degrees/pixel):
$$\text{Longitude } \lambda = \lambda_0 + (x_{\text{pixel}} \cdot \Delta_x)$$
$$\text{Latitude } \phi = \phi_0 - (y_{\text{pixel}} \cdot \Delta_y)$$
The $y$-pixel offset is inverted because the image $y$-axis increases downward, whereas geographical latitude increases upward. The coordinates are exported to a standard GeoJSON database.

### C. Georeferencing a Tiled Patch
When the input image was cut by the `tile` command (milestone 01) and `patches.json` sits in its folder or up to three folders above, `predict` georeferences it from the manifest: pixel (x, y) maps to the projected position (origin_x + x * pixel_size, origin_y - y * pixel_size) in the patch's EPSG code, which `rasterio` converts to WGS84 longitude and latitude. The output reports the ground resolution (`gsd_m_per_px`) and `georeferenced: true`. Other images fall back to the anchor and scale above and are marked `georeferenced: false`; `--anchor_lat`, `--anchor_lon` and `--deg_per_px` set that fallback.

---

## 📄 3. GeoJSON Schema Shared With the Dashboard

`predict` writes one FeatureCollection that the dashboard imports (milestone 05):

*   **Geometry**: a Polygon in WGS84 longitude and latitude, ring closed, as RFC 7946 requires.
*   **Feature properties**: `id`, `label`, `confidence`, `area_px`, `pixel_ring` (the outline in image pixels, one point fewer than the closed geometry ring) and, after `label-defects`, `defects`.
*   **`rooftop_meta`** (a foreign member of the collection): `image_name`, `image_width`, `image_height`, `gsd_m_per_px` (null when unknown), `georeferenced` and `model_type`.

The dashboard places each roof from `pixel_ring`, never by inverting the geographic geometry, so a roof lands on the right pixels even when the file is not georeferenced.

`predict` options: `--threshold` (U-Net probability cut-off, default 0.5), `--conf` (YOLO minimum score, default 0.25), `--img_size` (U-Net input size, which must match the size it was trained at; default 256), `--simplify`, `--min_area` and the anchor flags.
