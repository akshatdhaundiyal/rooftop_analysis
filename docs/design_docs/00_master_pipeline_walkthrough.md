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
                 │
                 ▼
[ Milestone 07: Gemini Defect Labelling ] ──(07_defect_labelling.md)
```

---

## 🌊 Milestone Workflow & Transitions

### 🌲 [Milestone 01: Spatial Data Loading & Preparation](file:///d:/lab/projects/rooftop_analysis/docs/design_docs/01_data_preparation.md)
*   **Core Role**: Raw inputs loading, pairing of images with masks by filename, cutting of large GeoTIFF tiles into patches (`tile` command), and synchronized data augmentations without corrupting boundary annotations.
*   **Transition to next stage**: Yields augmented, normalized batches of shape `[B, 3, H, W]` along with matched pixel-label masks.

### 🧠 [Milestone 02: U-Net Semantic Segmentation](file:///d:/lab/projects/rooftop_analysis/docs/design_docs/02_unet_segmentation.md)
*   **Core Role**: Evaluates pixel classification maps, downsampling features to capture surrounding geographical contexts, and expanding them using skip connections to preserve edge locations.
*   **Transition to next stage**: Yields pixel probabilities $[0.0, 1.0]$ representing background vs. building confidence mappings.

### 🎯 [Milestone 03: YOLOv8 Instance Segmentation](file:///d:/lab/projects/rooftop_analysis/docs/design_docs/03_yolov8_instance.md)
*   **Core Role**: Moves from standard pixel classification to instance segmentation, allowing adjacent or neighboring buildings to be separated into unique bounding boxes and distinct shapes.
*   **Transition to next stage**: Generates separate polygon label coordinate arrays for individual building shapes.

### 📐 [Milestone 04: Spatial Vectorization & Geographic CRS Projection](file:///d:/lab/projects/rooftop_analysis/docs/design_docs/04_vectorization_projection.md)
*   **Core Role**: Translates prediction probability matrices into vector outlines with Suzuki-Abe boundary tracing and RDP simplification, gives each roof a confidence from the model output, and places pixels on the map (true coordinates for tiled patches, an anchor and scale otherwise). Exports GeoJSON that carries both the map geometry and the pixel outline.
*   **Transition to next stage**: Yields structured GIS spatial databases for dashboard consumption.

### 🖥️ [Milestone 05: Web GIS Viewport & Real-Time Analytics](file:///d:/lab/projects/rooftop_analysis/docs/design_docs/05_web_gis_dashboard.md)
*   **Core Role**: Embeds panning and zoom viewports to interact with satellite scenes. Traces roofs from the displayed image in the browser, imports GeoJSON from the backend, and runs Shoelace area calculations on the shapes to estimate solar module counts, energy yields, and grid carbon offset numbers.
*   **Transition to next stage**: Provides fully interactive offline analysis previews for custom sat imagery.

### 🐳 [Milestone 06: Unified Containerization & Orchestration](file:///d:/lab/projects/rooftop_analysis/docs/design_docs/06_containerization.md)
*   **Core Role**: Standardizes delivery environments using Node Alpine multi-stage builders and slim Python uv wrappers, configuring volume persistence mounts and context-ignore speed-ups.

### 🔍 [Milestone 07: Gemini Defect Labelling](file:///d:/lab/projects/rooftop_analysis/docs/design_docs/07_defect_labelling.md)
*   **Core Role**: Sends a crop of each detected roof to Gemini (an explicit, capped CLI step that uploads imagery to Google) and records the defects it finds in that roof's GeoJSON properties.
*   **Transition to next stage**: Yields a GeoJSON file the dashboard imports to show each roof's defects.
