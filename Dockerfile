# Dockerfile for Whisper STT on Jetson Orin Nano with JetPack 6.2
# Uses OpenAI's whisper with CUDA support from host libraries

# Ubuntu image is significantly smaller than nvcr.io/nvidia/l4t-jetpack:r36.4.0
FROM ubuntu:22.04

# Set working directory
WORKDIR /app

# Install only essential runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-pip \
    wget \
    xz-utils \
    libopenblas-dev \
    && rm -rf /var/lib/apt/lists/*

# Download static ffmpeg build for ARM64 (no dependencies needed)
RUN wget https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-arm64-static.tar.xz && \
    tar xf ffmpeg-release-arm64-static.tar.xz && \
    mv ffmpeg-*-arm64-static/ffmpeg /usr/local/bin/ && \
    mv ffmpeg-*-arm64-static/ffprobe /usr/local/bin/ && \
    rm -rf ffmpeg-* && \
    apt-get purge -y wget xz-utils && \
    apt-get autoremove -y

# Upgrade pip and install build tools
RUN pip3 install --no-cache-dir --upgrade pip setuptools wheel

# Install NumPy 1.x (required for PyTorch compatibility)
RUN pip3 install --no-cache-dir 'numpy<2'

# Install NVIDIA PyTorch with CUDA support for JetPack 6.x
RUN pip3 install --no-cache-dir \
    https://developer.download.nvidia.com/compute/redist/jp/v61/pytorch/torch-2.5.0a0+872d972e41.nv24.08.17622132-cp310-cp310-linux_aarch64.whl

# Install Python dependencies
RUN pip3 install --no-cache-dir \
    tiktoken \
    numba \
    tqdm \
    more-itertools \
    openai \
    fastapi \
    "uvicorn[standard]" \
    python-multipart \
    pydantic \
    prometheus-client \
    psutil

# Install OpenAI's whisper WITHOUT torch dependencies (we already installed PyTorch)
RUN pip3 install --no-cache-dir --no-deps openai-whisper

# Copy application code
COPY app/ /app/

# Create directory for models (will be downloaded on first run)
RUN mkdir -p /app/models

# Expose port
EXPOSE 8000

# Health check using urllib (no extra dependencies needed)
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

# Run the application
CMD ["python3", "main.py"]
