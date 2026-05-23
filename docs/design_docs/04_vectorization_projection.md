# 📐 Milestone 04: Spatial Vectorization & CRS Projection

This milestone covers the technical architecture, mathematical formulations, and logical steps of the **Spatial Vectorization and Coordinate Reference System (CRS) Projection** pipeline.

---

## 🌊 1. Boundary Vectorization Pipeline

The vectorization process (`backend/src/inference.py`) converts raw pixel-level matrices output by deep learning models into structured vector polygons.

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
3.  **Ramer-Douglas-Peucker (RDP) Simplification**: Simplifies and smooths traced contours to eliminate pixel-level sensor noise and output straight lines matching clean building geometry.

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
