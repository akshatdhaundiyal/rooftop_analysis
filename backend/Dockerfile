# Use python:3.12-slim as base
FROM python:3.12-slim

# Install system dependencies required for OpenCV, PyTorch, and general execution
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    curl \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install uv package manager
RUN pip install --no-cache-dir uv

# Set the working directory
WORKDIR /app

# Copy dependency configuration files
COPY pyproject.toml uv.lock ./

# Synchronize python dependencies (cached unless locks change)
RUN uv sync --frozen --no-install-project --no-dev

# Copy the source code
COPY . .

# Complete synchronization (including current project workspace source files)
RUN uv sync --frozen --no-dev

# Place the virtual environment's bin folder on the PATH
ENV PATH="/app/.venv/bin:$PATH"

# Default command to hold the container active in Compose
CMD ["sleep", "infinity"]
