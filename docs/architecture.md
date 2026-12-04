# System Architecture & Technical Specifications

This document outlines the architecture, data flows, and technical design decisions for the **Rooftop Boundary Detection & Analytics Workspace**.

---

## 🗺️ 1. High-Level Architecture Overview

The system is designed as a decoupled, multi-tier workspace consisting of an offline, high-throughput **Deep Learning Training & Inference Workspace** (Python backend) and an online, highly interactive **Spatial Analytics Web Dashboard** (Nuxt 4 / Vue 3 frontend).

```mermaid
graph TD
    subgraph Python ML Workspace
        A[Satellite Imagery Dataset] -->|tile: patches + patches.json| A2[PNG patches]
        A2 -->|Dataset Loading & Augmentation| B[backend/models/dataset.py]
        B -->|Train Batches| C[backend/train_unet.py / backend/train_yolo.py]
        C -->|Saves Weight Checkpoints| D[(backend/checkpoints/)]
        D -->|Model Weights| E[backend/inference.py]
        F[Target Aerial Photo] -->|Forward Pass| E
        E -->|Output Predictions| G[Visual Overlays & PNG Masks]
        E -->|backend/vectorize.py: trace, simplify, georeference| H[GeoJSON Boundaries]
        H -->|label-defects via Gemini| H2[GeoJSON with defects]
    end

    subgraph Nuxt 4 Vue 3 Frontend
        I[Satellite Presets] -->|Rendering Engine| K[frontend/app/components/SatelliteCanvas.vue]
        J[Custom Uploads] -->|Edge tracing in the browser| K
        K -->|Reactive Polygons| L[frontend/app/components/MetricsPanel.vue]
        K -->|Simulated Activations| M[frontend/app/components/ModelVisualizer.vue]
        K -->|GIS & Label Arrays| N[frontend/app/components/ExportPanel.vue]
        L -->|Spatial Calculations| O[Solar & Carbon Analytics]
        N -->|Downloads| P[GeoJSON / YOLO / COCO Files]
    end

    H -.->|Import GeoJSON| K
    H2 -.->|Import GeoJSON| K
    H -.->|Interoperable GeoJSON standard| P
```

---

## 🧠 2. Deep Learning Architectural Layers

The Python workspace implements two separate Deep Learning architectures to provide both bounding-box location and pixel-level segment classification.

### A. U-Net Semantic Segmentation (`backend/models/unet.py`)
U-Net is an elegant fully convolutional network (FCN) designed for precise pixel segmentation. It consists of a symmetric **Contracting Path (Encoder)** to extract semantic features and an **Expanding Path (Decoder)** to recover spatial details.

*   **Contracting Path (Encoder)**:
    *   Takes an input image of shape `[B, 3, H, W]`.
    *   Consists of double $3 \times 3$ convolutions (with BatchNorm and ReLU) followed by $2 \times 2$ Max Pooling.
    *   Spatially downsamples features while doubling the channel depth: `64 -> 128 -> 256 -> 512 -> 1024`.
*   **Bottleneck**:
    *   Processes deep semantic embeddings with a channels-depth of `1024` using double $3 \times 3$ convolutions.
*   **Expanding Path (Decoder)**:
    *   Upsamples deep feature maps using $2 \times 2$ Transposed Convolutions (or Bilinear Interpolation).
    *   **Skip Connections**: Concatenates upsampled features with high-resolution features directly from the contracting path. This is a critical design choice for building boundary detection, as it recovers spatial details lost during pooling.
    *   Processes concatenated feature maps with double $3 \times 3$ convolutions.
*   **Output Segment Classification**:
    *   A final $1 \times 1$ convolution maps the `64` channels to a single output channel of shape `[B, 1, H, W]`.
    *   Applying a Sigmoid function maps pixels to the probability interval $[0.0, 1.0]$, representing background ($0.0$) vs. building rooftop ($1.0$).

### B. YOLOv8 Instance Segmentation (`backend/models/yolov8_detector.py`)
YOLOv8 is a state-of-the-art, real-time object detection and instance segmentation model. Unlike U-Net (which assigns pixel classes but cannot differentiate neighboring houses as separate objects), YOLOv8 performs **Instance Segmentation** using:
*   **CSPDarknet53 Backbone**: Extracts multi-scale visual features.
*   **Path Aggregation Network (PANet) Neck**: Fuses low-level spatial features with high-level semantics.
*   **Decoupled Heads**: Predicts both object bounding boxes (location coordinates) and individual pixel masks (segment paths) for each house.

---

## 🧮 3. Mathematical Optimization & Metrics

### A. Loss Function: BCE-Dice Loss (`backend/train_unet.py`)
Aerial satellite segmentations suffer from heavy class imbalance (rooftops usually cover less than 15% of a geographic scene). Standard Binary Cross Entropy (BCE) loss tends to favor background predictions. We address this using a **hybrid BCE-Dice Loss**:

$$\mathcal{L}_{\text{hybrid}} = w \cdot \mathcal{L}_{\text{BCE}} + (1 - w) \cdot \mathcal{L}_{\text{Dice}}$$

1.  **Binary Cross Entropy (BCE) Loss**:
    Optimizes individual pixel classification accuracy:
    $$\mathcal{L}_{\text{BCE}} = -\frac{1}{N} \sum_{i=1}^N \left[ y_i \log(\hat{y}_i) + (1 - y_i) \log(1 - \hat{y}_i) \right]$$

2.  **Dice Loss (Overlap Metric)**:
    Measures global overlap between predicted masks and ground-truth masks, directly maximizing the Intersection-over-Union (IoU) profile:
    $$\mathcal{L}_{\text{Dice}} = 1 - \frac{2 \sum_{i=1}^N p_i g_i + \epsilon}{\sum_{i=1}^N p_i + \sum_{i=1}^N g_i + \epsilon}$$
    *(where $p_i$ is predicted probability, $g_i$ is ground truth, and $\epsilon = 10^{-5}$ prevents division by zero).*

### B. Spatial Boundary Vectorization (`backend/src/vectorize.py`)
To translate raw model probability arrays into editable geometries:
1.  Model output probability map $P \in \mathbb{R}^{H \times W}$ is thresholded to a binary mask $B \in \{0, 255\}^{H \times W}$.
2.  OpenCV's **Suzuki-Abe Contour Extraction Algorithm** (`cv2.findContours`) traces outer boundaries, converting contiguous blobs of white pixels into lists of coordinate coordinates.
3.  Polygons are simplified using the **Ramer-Douglas-Peucker (RDP) Algorithm** with a tolerance of a fraction of each contour's perimeter, and contours below a minimum area are dropped. Each roof gets a confidence from the model output.

---

## 🌐 4. Frontend Client-Side Engine

The Nuxt 4 Vue 3 SPA is engineered to deliver highly responsive, low-latency client-side calculations without forcing dependency on live GPU inference servers.

### A. Real-Time Spatial Area Shoelace Calculations (`frontend/app/components/MetricsPanel.vue`)
To compute rooftop areas in square meters directly from canvas pixel vectors, the system employs the **Shoelace Formula (Gauss's Area Formula)**:

$$\text{Area}_{\text{pixels}} = \frac{1}{2} \left| \sum_{i=1}^{n-1} (x_i y_{i+1} - x_{i+1} y_i) + (x_n y_1 - x_1 y_n) \right|$$

Then, physical area in square meters is computed dynamically using the configurable Ground Sample Distance (GSD) scale $S$ (pixels/meter):

$$\text{Area}_{m^2} = \frac{\text{Area}_{\text{pixels}}}{S^2}$$

### B. Client-Side Roof Detection (Sobel Edge Tracing)
The dashboard traces roofs from the pixels of whichever image is displayed, presets and uploads alike, using a deterministic pipeline in `frontend/app/utils/detection.ts` (full steps in milestone 05). The Sobel stage:
*   Convert pixels to Grayscale.
*   Convolve with horizontal ($G_x$) and vertical ($G_y$) kernels to extract spatial gradients:

$$G_x = \begin{bmatrix} -1 & 0 & 1 \\ -2 & 0 & 2 \\ -1 & 0 & 1 \end{bmatrix} * I, \quad G_y = \begin{bmatrix} -1 & -2 & -1 \\ 0 & 0 & 0 \\ 1 & 2 & 1 \end{bmatrix} * I$$

*   Compute gradient magnitude at each pixel: $M = \sqrt{G_x^2 + G_y^2}$.
*   Threshold $M$ to isolate roof boundary vectors.

### C. SSR-Safe Architecture & Client-Side Hydration
Since the Nuxt 4 application uses Server-Side Rendering (SSR) for initial HTML assembly and Nitro compilation, it executes component setup methods in a Node.js runtime environment before serving client assets.
*   **The Challenge**: Standard DOM and browser-specific APIs (such as `new Image()`, `window`, or `document`) do not exist inside Node.js and throw compilation or runtime errors (e.g., `ReferenceError: Image is not defined`) if executed on the server.
*   **The Architectural Fix**: Browser-only globals are safely decoupled using logical environment checks:
    ```typescript
    const img = typeof window !== 'undefined' ? new Image() : null
    ```
*   **Execution Safety**: Downstream listeners (`img.onload`), reactive watchers (`watch(presetImage)`), and lifecycle modifiers are wrapped inside matching conditional blocks (`if (img)`) or placed within the `onMounted` lifecycle hook, which guarantees execution exclusively in the browser context.
