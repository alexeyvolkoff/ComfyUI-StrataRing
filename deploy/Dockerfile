# ==============================================================================
# ComfyUI-StrataRing Cloud Container (RunPod / Vast.ai / Docker)
# Runs full 26-40 GB BF16 DiT models (Krea 2, MiniMax H3, Z-Image) on 8-16 GB GPUs
# Strictly SFW open-weight setup; models are fetched at runtime via STRATARING_PRESET.
# ==============================================================================
FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    COMFY_DIR=/opt/ComfyUI \
    COMFY_PORT=8188 \
    STRATARING_PRESET=krea2 \
    STRATARING_BG_DOWNLOAD=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv python3-pip python3-dev \
        git curl ca-certificates ffmpeg aria2 \
        libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

# PyTorch CUDA 12.8 (supports Ampere / Ada / Hopper / Blackwell RTX 50-series)
RUN pip install --upgrade pip wheel setuptools && \
    pip install --index-url https://download.pytorch.org/whl/cu128 \
        torch torchvision torchaudio && \
    pip install "huggingface_hub[hf_transfer]" hf_transfer comfy-kitchen

# Install latest ComfyUI
RUN git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git "${COMFY_DIR}" && \
    pip install -r "${COMFY_DIR}/requirements.txt"

# Install ComfyUI-Manager
RUN git clone --depth 1 https://github.com/ltdrdata/ComfyUI-Manager.git \
        "${COMFY_DIR}/custom_nodes/ComfyUI-Manager" && \
    if [ -f "${COMFY_DIR}/custom_nodes/ComfyUI-Manager/requirements.txt" ]; then \
        pip install -r "${COMFY_DIR}/custom_nodes/ComfyUI-Manager/requirements.txt"; \
    fi

# Install ComfyUI-StrataRing directly from this repository
COPY . "${COMFY_DIR}/custom_nodes/ComfyUI-StrataRing"
RUN mkdir -p "${COMFY_DIR}/user/default/workflows" && \
    cp -f "${COMFY_DIR}/custom_nodes/ComfyUI-StrataRing"/workflows/*.json \
          "${COMFY_DIR}/user/default/workflows/" && \
    chmod +x "${COMFY_DIR}/custom_nodes/ComfyUI-StrataRing/deploy/start.sh" \
             "${COMFY_DIR}/custom_nodes/ComfyUI-StrataRing/deploy/download_models.py" \
             "${COMFY_DIR}/custom_nodes/ComfyUI-StrataRing/deploy/vast_provision.sh"

EXPOSE 8188
WORKDIR /opt/ComfyUI

ENTRYPOINT ["/opt/ComfyUI/custom_nodes/ComfyUI-StrataRing/deploy/start.sh"]
