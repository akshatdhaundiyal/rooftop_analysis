# 🛰️ Antigravity Agent pair-Programming Instructions

This document preserves the development patterns, architectural rules, and documentation standards established for the **Rooftop Boundary Detection & Analytics Workspace**. Any agent working on this codebase must follow these instructions strictly.

---

## 🏗️ 1. Decoupled Workspace Architecture

The system consists of two separate, self-contained components:
1.  **`backend/`**: A deep learning Python workspace running semantic segmentation (U-Net) and instance segmentation (YOLOv8) models via an `argparse` CLI orchestrator (`src/main.py`). Synchronized using `uv`.
2.  **`frontend/`**: An interactive client-side GIS dashboard built with Nuxt 4, Vue 3, and TailwindCSS. Runs client-side Shoelace area calculations, solar estimations, Snapping Digitizers, and Sobel edge filters.

---

## 🐳 2. Dockerization & Compose Standards

Both backend and frontend are containerized and orchestrated globally:
*   **Root `docker-compose.yml`**: Composes services and exposes the Nuxt frontend to host port `3000`. Maps critical persistent directories for machine learning files:
    *   `./backend/data:/app/data` (datasets)
    *   `./backend/checkpoints:/app/checkpoints` (model weights)
    *   `./backend/output:/app/output` (GeoJSON and mask exports)
*   **Backend Dockerfile (`backend/Dockerfile`)**:
    *   Must use a python slim image (`python:3.12-slim`).
    *   Must install required system libraries for OpenCV and PyTorch execution: `libgl1`, `libglib2.0-0`, `libgomp1`, `curl`, and `build-essential`.
    *   Must leverage `uv` to cache and restore environment dependencies from `pyproject.toml`/`uv.lock`.
    *   Must keep the container alive in Compose using `sleep infinity` or `stdin_open: true`/`tty: true` to allow CLI runs via `docker compose exec backend uv run src/main.py <args>`.
*   **Frontend Dockerfile (`frontend/Dockerfile`)**:
    *   Must use a multi-stage Alpine build (`node:20-alpine`).
    *   Stage 1 (`builder`) handles package installation and runs `npm run build`.
    *   Stage 2 (`runner`) copies only the compiled `.output/` Nitro bundle, keeping the image small. Binds the server to `0.0.0.0:3000`.

---

## 🚀 3. Crucial Build Performance Optimization (.dockerignore)

> [!IMPORTANT]
> **Build Context Optimization**
> * You **must** maintain `.dockerignore` files in both the `backend/` and `frontend/` subfolders.
> * Always exclude large local dependency directories (like `.venv/`, `node_modules/`, `.nuxt/`, `.output/`) and dataset/weights volumes (`data/`, `checkpoints/`, `output/`).
> * This prevents Docker from copying hundreds of megabytes of local data into the build context, reducing context transfer times from minutes to milliseconds.

---

## 🔌 4. Port Conflict Resolution
*   If starting the frontend container fails with `port is already allocated` on `3000`, check for running processes on the host (e.g., local Nuxt dev servers).
*   Advise the user to stop the local process or map the host port in `docker-compose.yml` to a different port (such as `3001:3000`).

---

## 📄 5. Milestone Documentation Standards

All design, architectural, and mathematical documentation must follow these guidelines:
*   **Directory Location**: All documentation must be located in [docs/design_docs/](file:///d:/lab/projects/rooftop_analysis/docs/design_docs/).
*   **Naming Format**: Files must be named in numbered milestone sequence: `XX_milestone_name.md` (e.g., `01_data_preparation.md`, `02_unet_segmentation.md`).
*   **Walkthrough Index**: The master index file **must** be named `00_master_pipeline_walkthrough.md`. It links to all sequential milestone documents and describes logical transitions.
*   **Unified Content**: Do not split files into high-level and detailed guides. Instead, each milestone document should consolidate both:
    1.  A clean, logical step-by-step pipeline walkthrough.
    2.  Detailed algorithmic, mathematical, and implementation specifications (e.g., U-Net layer matrices, BCE-Dice losses, RDP distances, and Shoelace equations).
*   **Pruning**: Never allow duplicate or un-numbered design guides to remain in the directory.
