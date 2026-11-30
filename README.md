# 🛰️ Rooftop Boundary Detection & Spatial Analytics Workspace

This workspace is a professional, fully separated machine learning and spatial engineering suite. It contains a self-contained deep learning python backend and a responsive client-side GIS dashboard built with **Nuxt 4** and **Vue 3**.

---

## 📁 Repository Layout

```
rooftop_analysis/
├── backend/                       # Python ML Deep Learning Workspace
│   ├── pyproject.toml             # Python package manager (PyTorch, Ultralytics, rasterio, Gemini SDK)
│   ├── .env.example               # Names the Gemini settings; copy to .env (git-ignored)
│   ├── src/                       # Main Python source folder
│   │   ├── main.py                # argparse CLI orchestrator
│   │   ├── tiling.py              # Cuts large GeoTIFF tiles into PNG patches + patches.json
│   │   ├── synthetic.py           # Seedable synthetic scene generator (both trainers)
│   │   ├── train_unet.py          # PyTorch U-Net training with validation (synthetic & real)
│   │   ├── train_yolo.py          # YOLOv8 instance-segmentation training wrapper
│   │   ├── yolo_labels.py         # Mask -> YOLO polygon labels and dataset builder
│   │   ├── inference.py           # Model inference and visual overlays
│   │   ├── vectorize.py           # Contour tracing, simplification, georeferencing, GeoJSON
│   │   ├── defects.py             # Gemini defect labelling of detected roofs
│   │   └── models/                # Dataset loader, U-Net and YOLO wrapper
│   ├── tests/                     # pytest suite (CPU only, no network)
│   └── checkpoints/               # Persisted model weight checkpoint storage
│
├── frontend/                      # Nuxt 4 Vue 3 Spatial Dashboard
│   ├── package.json               # Vue 3 package dependencies and test script
│   ├── tsconfig.json              # TypeScript configuration
│   ├── public/presets/            # Generated high-resolution satellite presets
│   ├── tests/                     # Vitest suite for the pure modules in app/utils
│   └── app/                       # App templates, CSS styles, GIS components and utils
│
├── docs/                          # Architectural & step-by-step design documentation
│   ├── architecture.md
│   └── design_docs/               # Milestones 00 (index) to 07
│
└── README.md                      # Unified coordinator guide (this file)
```

---

## 🐍 1. Backend ML Setup & Commands

The backend contains modular scripts to prepare data, train and evaluate PyTorch U-Net and YOLOv8 models, export GeoJSON, and label roof defects.

### Setup Backend Environment
We recommend using `uv` to instantly synchronize packages and virtual environment profiles:

```bash
# Enter backend workspace
cd backend

# Sync all PyTorch, Ultralytics, rasterio and Gemini SDK packages
uv sync
```

Alternatively, configure using standard pip:
```bash
cd backend
pip install torch torchvision ultralytics albumentations opencv-python scikit-image matplotlib numpy rasterio google-genai python-dotenv pytest
```

### Run the backend tests
```bash
cd backend
uv run pytest
```

### Execution Tasks
Run `uv run src/main.py` inside the `backend/` directory to print CLI task flags:

#### A. Cut large tiles into training patches
Cuts GeoTIFF (or PNG) image and mask tiles into PNG patches, splitting train and validation by source tile, and writes `patches.json` so `predict` can georeference each patch:
```bash
uv run src/main.py tile --image_dir data/airs/images --mask_dir data/airs/masks --output_dir data/patches --patch_size 512
```

#### B. Train PyTorch U-Net
Runs U-Net training with a held-out validation set, keeping the checkpoint with the best validation IoU. If no paths are supplied, it generates **synthetic satellite scenes** and masks to verify compilation:
```bash
# Run quick verification synthetic training
uv run src/main.py train-unet --epochs 3 --batch_size 2

# Train on the patches written by the tile command
uv run src/main.py train-unet --data_dir data/patches --epochs 20 --img_size 512

# Train on one folder of images and masks (a share is held out for validation)
uv run src/main.py train-unet --image_dir /path/to/images --mask_dir /path/to/masks --epochs 20
```

#### C. Train YOLOv8 Custom Models
Trains YOLOv8 instance segmentation on polygon labels generated from masks. Outputs land in `backend/runs/segment/`:
```bash
# Synthetic scenes
uv run src/main.py train-yolo --epochs 2 --imgsz 128

# The patches written by the tile command
uv run src/main.py train-yolo --from_masks data/patches --epochs 20 --imgsz 512
```

#### D. Predict & Export GeoJSON GIS Boundaries
Evaluates an image, traces and simplifies roof outlines, and writes visual overlays, a binary mask, and **GeoJSON** with a confidence for every roof. `--img_size` must match the size the U-Net was trained at:
```bash
uv run src/main.py predict --model_type unet --model_path checkpoints/unet_synth.pth --image_path data/synthetic/unet/images/scene_000.png --output_dir output/
```
A patch cut by `tile` is georeferenced from `patches.json`; any other image uses the `--anchor_lat`, `--anchor_lon` and `--deg_per_px` flags. Load the resulting `output/output_boundaries.geojson` in the dashboard with **Import GeoJSON from backend**.

#### E. Label roof defects with Gemini
> [!WARNING]
> This step uploads crops of your roofs to Google's Gemini API. Run it only on imagery you may share, and note it sends at most `--max_roofs` crops per run.

Put your key in `backend/.env` (never committed), then label the roofs in a `predict` output:
```bash
cp .env.example .env
uv run src/main.py label-defects --geojson output/output_boundaries.geojson --image_path data/synthetic/unet/images/scene_000.png --max_roofs 3
```
The labelled file is written next to the input as `output_boundaries_defects.geojson`. To resume an interrupted run without sending labelled roofs again, pass that file back as `--geojson`. Details and the privacy note are in `docs/design_docs/07_defect_labelling.md`.

---

## 💻 2. Frontend Nuxt 4 Setup & Commands

The frontend is an interactive SPA providing panning viewports, manual drawing tools, in-browser roof tracing, GeoJSON import, active solar area calculations, and layer activation simulators.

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

### Run the frontend tests
```bash
cd frontend
npm run test
```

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
- **`backend`** (CLI mode): Provides a slim python runtime with complete CV & PyTorch capabilities, kept active in the background for manual/scheduled executions. It reads `backend/.env` when that file exists.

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
docker compose exec backend uv run src/main.py predict --model_type unet --model_path checkpoints/unet_synth.pth --image_path data/synthetic/unet/images/scene_000.png --output_dir output/
```

> [!TIP]
> **Host Synchronization & Persistence**
> Because local directories (`backend/data`, `backend/checkpoints`, and `backend/output`) are mounted into the container, all generated checkpoints and GeoJSON polygon exports are instantly persisted and synchronized back to your local computer's workspace!
