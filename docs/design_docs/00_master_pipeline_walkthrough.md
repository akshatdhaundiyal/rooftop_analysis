# 🗺️ Master Pipeline Milestone Index & Walkthrough

This document serves as the sequential index and logical walkthrough for all **Milestone Design Documents** in the **Rooftop Boundary Detection & Analytics Workspace**.

---

## 📈 Sequential Project Milestones

The entire workspace development lifecycle and execution flow is structured into seven distinct, sequentially numbered milestones. Click on any milestone to open its detailed design document:

```
[ Milestone 01: Data Preparation ] ──(01_data_preparation.md)
                 │
                 ▼
[ Milestone 02: U-Net Semantic Segmentation ] ──(02_unet_segmentation.md)
                 │
                 ▼
[ Milestone 03: YOLOv8 Instance Segmentation ] ──(03_yolov8_instance.md)
                 │
                 ▼
[ Milestone 04: Spatial Vectorization & CRS Projection ] ──(04_vectorization_projection.md)
                 │
                 ▼
[ Milestone 05: Web GIS Viewport & Analytics ] ──(05_web_gis_dashboard.md)
                 │
                 ▼
[ Milestone 06: Containerized Compose Orchestration ] ──(06_containerization.md)
```

---

## 🌊 Milestone Workflow & Transitions

### 🌲 [Milestone 01: Spatial Data Loading & Preparation](file:///d:/lab/projects/rooftop_analysis/docs/design_docs/01_data_preparation.md)
*   **Core Role**: Raw inputs loading and data augmentations. remap raw imagery to the correct color spaces and perform synchronized geometric transformations to expand dataset diversity without corrupting boundary annotations.
*   **Transition to next stage**: Yields augmented, normalized batches of shape `[B, 3, H, W]` along with matched pixel-label masks.

### 🧠 [Milestone 02: U-Net Semantic Segmentation](file:///d:/lab/projects/rooftop_analysis/docs/design_docs/02_unet_segmentation.md)
*   **Core Role**: Evaluates pixel classification maps, downsampling features to capture surrounding geographical contexts, and expanding them using skip connections to preserve edge locations.
*   **Transition to next stage**: Yields pixel probabilities $[0.0, 1.0]$ representing background vs. building confidence mappings.

### 🎯 [Milestone 03: YOLOv8 Instance Segmentation](file:///d:/lab/projects/rooftop_analysis/docs/design_docs/03_yolov8_instance.md)
*   **Core Role**: Moves from standard pixel classification to instance segmentation, allowing adjacent or neighboring buildings to be separated into unique bounding boxes and distinct shapes.
*   **Transition to next stage**: Generates separate polygon label coordinate arrays for individual building shapes.

### 📐 [Milestone 04: Spatial Vectorization & Geographic CRS Projection](file:///d:/lab/projects/rooftop_analysis/docs/design_docs/04_vectorization_projection.md)
*   **Core Role**: Translates prediction probability matrices into smooth vector structures using Suzuki-Abe boundary tracing and RDP vertex pruning. REMAPS pixel-level points into WGS84 degree locations using scale factor scales, exporting standard GeoJSON database files.
*   **Transition to next stage**: Yields structured GIS spatial databases for dashboard consumption.

### 🖥️ [Milestone 05: Web GIS Viewport & Real-Time Analytics](file:///d:/lab/projects/rooftop_analysis/docs/design_docs/05_web_gis_dashboard.md)
*   **Core Role**: Embeds panning and zoom viewports to interact with satellite scenes. Executes Shoelace area calculations on vector shapes to estimate physical solar module counts, energy yields, and grid carbon offset numbers.
*   **Transition to next stage**: Provides fully interactive offline analysis previews for custom sat imagery.

### 🐳 [Milestone 06: Unified Containerization & Orchestration](file:///d:/lab/projects/rooftop_analysis/docs/design_docs/06_containerization.md)
*   **Core Role**: Standardizes delivery environments using Node Alpine multi-stage builders and slim Python uv wrappers, configuring volume persistence mounts and context-ignore speed-ups.
