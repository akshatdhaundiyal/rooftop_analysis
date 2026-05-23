# 🛰️ Rooftop Boundary Detection & Spatial Analytics Workspace

This workspace is a professional, fully separated machine learning and spatial engineering suite. It contains a self-contained deep learning python backend and a responsive client-side GIS dashboard built with **Nuxt 4** and **Vue 3**.

---

## 📁 Repository Layout

```
rooftop_analysis/
├── backend/                       # Python ML Deep Learning Workspace
│   ├── pyproject.toml             # Python package manager (PyTorch, Ultralytics, Albumentations)
│   ├── src/                       # Main Python source folder
│   │   ├── main.py                # argparse CLI orchestrator
│   │   ├── train_unet.py          # PyTorch U-Net training pipeline (synthetic & real)
│   │   ├── train_yolo.py          # YOLOv8 segmentation training wrapper
│   │   ├── inference.py           # Boundary inference & GeoJSON exporter
│   │   └── models/                # Modular model files
│   └── checkpoints/               # Persisted model weight checkpoint storage
│
├── frontend/                      # Nuxt 4 Vue 3 Spatial Dashboard
│   ├── package.json               # Vue 3 package dependencies
│   ├── tsconfig.json              # TypeScript configuration
│   ├── public/presets/            # Generated high-resolution satellite presets
│   └── app/                       # App templates, CSS styles, and GIS components
│
├── docs/                          # Architectural & step-by-step design documentation
│   ├── architecture.md
│   └── design_docs/
│       └── step_by_step_explanation.md
│
└── README.md                      # Unified coordinator guide (this file)
```

---

## 🐍 1. Backend ML Setup & Commands

The backend contains modular scripts to train and evaluate PyTorch U-Net and YOLOv8 models.

### Setup Backend Environment
We recommend using `uv` to instantly synchronize packages and virtual environment profiles:

```bash
# Enter backend workspace
cd backend

# Sync all PyTorch & Ultralytics packages
uv sync
```

Alternatively, configure using standard pip:
```bash
cd backend
pip install torch torchvision ultralytics albumentations opencv-python scikit-image matplotlib polars
```

### Execution Tasks
Run `uv run src/main.py` inside the `backend/` directory to print CLI task flags:

#### A. Train PyTorch U-Net
Runs U-Net training. If no paths are supplied, it generates **synthetic satellite fields** and masks on the fly to verify compilation:
```bash
# Run quick verification synthetic training
uv run src/main.py train-unet --epochs 3 --batch_size 2

# Train on custom real dataset
uv run src/main.py train-unet --image_dir /path/to/images --mask_dir /path/to/masks --epochs 20
```

#### B. Train YOLOv8 Custom Models
Custom train YOLOv8 segmentations using programmatic yaml generators:
```bash
uv run src/main.py train-yolo --epochs 2 --imgsz 128
```

#### C. Predict & Export GeoJSON GIS Boundaries
Evaluates an image, traces contour segments, and writes visual overlays, binary masks, and valid **GeoJSON** GIS vectors:
```bash
uv run src/main.py predict --model_type unet --model_path checkpoints/unet_synth.pth --image_path data/synthetic/images/scene_0.png --output_dir output/
```

---

## 💻 2. Frontend Nuxt 4 Setup & Commands

The frontend is an interactive SPA providing panning viewports, manual drawing tools, active solar area calculations, and layer activation simulators.

### Launch Frontend Server
1. Navigate to the `frontend/` directory:
   ```bash
   cd frontend
   ```
2. Install dependencies:
   ```bash
   npm install
   ```
3. Boot the development dev server:
   ```bash
   npm run dev
   ```
4. Load the page printed in your terminal (typically `http://localhost:3000`)!

### Production Build compilation
Verify structural compile profiles or prepare static production outputs:
```bash
cd frontend
npm run build
```
The application compiles client bundles and boots the SSR Nitro server with zero errors!

---

## 🐳 3. Containerized Workspace & Orchestration (Docker Compose)

For instant deployment without manual installation of local Python libraries or Node environments, we provide an optimized, fully orchestrated docker configuration.

### A. Run and Initialize Services
To build, install packages, and launch both decoupled services in detached mode, run:
```bash
docker compose up --build -d
```

This automatically orchestrates:
- **`frontend`** (Maps to host port `3000`): Operates the fully compiled, highly optimized Nuxt 4 Single Page Application.
- **`backend`** (CLI mode): Provides a slim python runtime with complete CV & PyTorch capabilities, kept active in the background for manual/scheduled executions.

---

### B. Automated / CLI Build & Run Verification

Use the following checks to verify that your containerized environment and Spatial GIS pipelines are active and healthy:

#### 1. Check Container Health & Status
Ensure both services are running and investigate their build outputs:
```bash
# Check if containers are successfully running
docker compose ps

# Inspect live compilation/runtime logs for Nuxt
docker compose logs frontend
```
Once initialized, access the dashboard at: `http://localhost:3000`

#### 2. Verify Backend ML dependencies
Run a fast, lightweight 1-epoch synthetic U-Net training task to verify PyTorch, torchvision, and Ultralytics are functioning:
```bash
docker compose exec backend uv run src/main.py train-unet --epochs 1 --batch_size 1
```

#### 3. Test GIS Boundary Inference & GeoJSON Export
Test a full forward-pass boundary extraction on a synthetic aerial photo and generate valid GeoJSON spatial vectors:
```bash
docker compose exec backend uv run src/main.py predict --model_type unet --model_path checkpoints/unet_synth.pth --image_path data/synthetic/images/scene_0.png --output_dir output/
```

> [!TIP]
> **Host Synchronization & Persistence**
> Because local directories (`backend/data`, `backend/checkpoints`, and `backend/output`) are mounted into the container, all generated checkpoints and GeoJSON polygon exports are instantly persisted and synchronized back to your local computer's workspace!
