# ── TripoSG Docker image ──────────────────────────────────────────────────────
# Supports: inference, batch processing, Gradio UI, REST API, and MCP server.
#
# Build:
#   docker build -t triposg .
#
# Run Gradio UI:
#   docker run --gpus all -p 7860:7860 triposg python mcp_server.py --transport sse --host 0.0.0.0
#
# Run REST API:
#   docker run --gpus all -p 8000:8000 triposg python server.py --host 0.0.0.0
#
# Run MCP server (SSE):
#   docker run --gpus all -p 8765:8765 triposg python mcp_server.py --transport sse --host 0.0.0.0 --port 8765

FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

# ── system dependencies ───────────────────────────────────────────────────────
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.10 python3-pip python3.10-dev \
        git wget curl \
        libgl1-mesa-glx libglib2.0-0 libsm6 libxext6 libxrender-dev \
        osmesa-utils libosmesa6-dev \
        ffmpeg \
    && rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/bin/python3.10 /usr/bin/python && \
    ln -sf /usr/bin/pip3 /usr/bin/pip

# ── working directory ─────────────────────────────────────────────────────────
WORKDIR /workspace

# ── Python dependencies ───────────────────────────────────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision \
        --index-url https://download.pytorch.org/whl/cu121 && \
    pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir \
        fastapi uvicorn python-multipart \
        mcp \
        pyrender \
        aiohttp

# ── copy source ───────────────────────────────────────────────────────────────
COPY . .

# ── environment ───────────────────────────────────────────────────────────────
ENV PYOPENGL_PLATFORM=osmesa
ENV TRIPOSG_DEVICE=cuda
ENV HF_HOME=/workspace/.cache/huggingface

# ── expose ports ─────────────────────────────────────────────────────────────
EXPOSE 7860 8000 8765

# ── default command: Gradio UI ───────────────────────────────────────────────
CMD ["python", "gradio_app.py", "--host", "0.0.0.0", "--port", "7860"]
