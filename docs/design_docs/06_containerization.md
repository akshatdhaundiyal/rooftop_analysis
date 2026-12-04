# 🐳 Milestone 06: Unified Containerization & Orchestration

This milestone covers the technical architecture, optimization pipelines, and orchestration configurations of the **Unified Containerization & Compose Orchestration** system.

---

## 🏗️ 1. Multi-Stage Frontend Build (`frontend/Dockerfile`)

To keep production deployment files extremely small and avoid dragging heavy dependencies (`node_modules`) to the cloud, the Nuxt 4 app uses a multi-stage Docker build:

```dockerfile
# Stage 1: Build the Nuxt application
FROM node:20-alpine AS builder
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci
COPY . .
RUN npm run build

# Stage 2: Optimized production runner
FROM node:20-alpine AS runner
WORKDIR /app
COPY --from=builder /app/.output ./.output
ENV NODE_ENV=production
ENV HOST=0.0.0.0
ENV PORT=3000
EXPOSE 3000
CMD ["node", ".output/server/index.mjs"]
```

---

## 🐍 2. Highly Optimized ML Backend (`backend/Dockerfile`)

The python deep learning container uses a slim Debian image and installs the lightning-fast `uv` package manager:
*   **Base Image**: `python:3.12-slim`
*   **System Dependencies**: Installs OpenGL rendering drivers (`libgl1`), GLib interfaces (`libglib2.0-0`), OpenMP parallel execution library (`libgomp1`), and general utilities (`curl`, `build-essential`).
*   **Package Synchronization**: Leverages `uv sync --frozen --no-dev` to load PyTorch, torchvision, and OpenCV in a completely isolated virtual environment under `/app/.venv/`.
*   **Environment PATH**: Appends `/app/.venv/bin` to the system environment path, making packages transparently executable.

---

## 🔗 3. Orchestration & Volume Persistency (`docker-compose.yml`)

The services are composed globally using Docker Compose:
*   **Ports**: Binds frontend port `3000` to the host system.
*   **Volume Mounts**: Bind-mounts local backend subfolders (`data`, `checkpoints`, and `output`) to `/app` inside the container. Any training weight exports (`.pth`) or GeoJSON boundaries written inside the container instantly reflect on the host filesystem!

```yaml
services:
  frontend:
    build:
      context: ./frontend
    container_name: rooftop-frontend
    ports:
      - "3000:3000"
    restart: unless-stopped

  backend:
    build:
      context: ./backend
    container_name: rooftop-backend
    volumes:
      - ./backend/data:/app/data
      - ./backend/checkpoints:/app/checkpoints
      - ./backend/output:/app/output
    env_file:
      - path: ./backend/.env
        required: false
    restart: unless-stopped
    stdin_open: true
    tty: true
```

The optional `env_file` hands `backend/.env` (for `GEMINI_API_KEY` and `GEMINI_MODEL`, see milestone 07) to the backend container so `label-defects` works through `docker compose exec`. The stack still starts when that file does not exist, and `.dockerignore` keeps `.env` out of the image.

---

## 🚀 4. Speed Optimization (`.dockerignore`)

Without Docker ignore filters, the builder transfers heavy local dependencies like `.venv` and Node modules back into the container build context. Adding `.dockerignore` files excludes these folders, reducing transfer times from **minutes to milliseconds** (virtually 0 bytes context transfer).
