#!/usr/bin/env bash
# ==============================================================================
# ComfyUI-StrataRing Provisioning Script for Vast.ai (vastai/comfy base image)
# ==============================================================================
# Usage in Vast.ai Template -> Environment Variables:
#   PROVISIONING_SCRIPT=https://raw.githubusercontent.com/alexeyvolkoff/ComfyUI-StrataRing/main/deploy/vast_provision.sh
#   STRATARING_PRESET=krea2          # krea2 (default, 35 GB) | zimage (21 GB) | minimax_h3 (64 GB) | all | none
#   STRATARING_UPDATE_COMFY=1        # 1 = update ComfyUI to latest master (recommended for Krea 2 & MiniMax H3)
#
# Recommended Vast.ai GPU filter:
#   gpu_ram>=12 cpu_ram>=64 disk_space>=80 pcie_bw>=10
#   (Runs full 26 GB Krea 2 BF16 & 40 GB MiniMax H3 BF16 on $0.15-$0.30/hr 12-16 GB GPUs!)
# ==============================================================================

set -euo pipefail

STRATARING_REPO="${STRATARING_REPO:-https://github.com/alexeyvolkoff/ComfyUI-StrataRing.git}"
STRATARING_BRANCH="${STRATARING_BRANCH:-main}"
STRATARING_PRESET="${STRATARING_PRESET:-krea2}"
STRATARING_UPDATE_COMFY="${STRATARING_UPDATE_COMFY:-1}"

# 1. Detect workspace, ComfyUI directory, and Python venv used by vastai/comfy
WORKSPACE="${WORKSPACE:-/workspace}"
if [ -d "${WORKSPACE}/ComfyUI" ]; then
    COMFY_DIR="${WORKSPACE}/ComfyUI"
elif [ -d "/opt/ComfyUI" ]; then
    COMFY_DIR="/opt/ComfyUI"
else
    COMFY_DIR="${WORKSPACE}/ComfyUI"
fi

if [ -x "/venv/main/bin/python" ]; then
    PY="/venv/main/bin/python"
    PIP="/venv/main/bin/pip"
elif [ -x "/opt/environments/python/comfyui/bin/python" ]; then
    PY="/opt/environments/python/comfyui/bin/python"
    PIP="/opt/environments/python/comfyui/bin/pip"
else
    PY="$(command -v python3)"
    PIP="${PY} -m pip"
fi

echo "======================================================================"
echo "  StrataRing Cloud Provisioning (Vast.ai)"
echo "  ComfyUI dir : ${COMFY_DIR}"
echo "  Python      : ${PY}"
echo "  Preset      : ${STRATARING_PRESET}"
echo "======================================================================"

# Quick hardware summary so the user can immediately verify RAM / VRAM / PCIe
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,pcie.link.gen.current,pcie.link.width.current --format=csv,noheader || true
fi
RAM_GB="$(awk '/MemTotal/ {printf "%.0f", $2/1024/1024}' /proc/meminfo 2>/dev/null || echo 0)"
echo "[StrataRing] Host System RAM: ${RAM_GB} GB"
if [ "${RAM_GB}" -gt 0 ] && [ "${RAM_GB}" -lt 48 ]; then
    echo "[StrataRing] WARNING: ${RAM_GB} GB host RAM detected. Krea 2 BF16 recommends >=48 GB RAM and MiniMax H3 BF16 recommends >=64 GB RAM."
fi

# 2. Ensure ComfyUI is present and up to date (required for Krea 2 / MiniMax H3 native nodes)
if [ ! -d "${COMFY_DIR}" ]; then
    git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git "${COMFY_DIR}"
    ${PIP} install --no-cache-dir -r "${COMFY_DIR}/requirements.txt"
elif [ "${STRATARING_UPDATE_COMFY}" = "1" ] && [ -d "${COMFY_DIR}/.git" ]; then
    echo "[StrataRing] Updating ComfyUI to latest master..."
    git -C "${COMFY_DIR}" fetch --depth 1 origin master || true
    git -C "${COMFY_DIR}" reset --hard origin/master || true
    ${PIP} install --no-cache-dir -q -r "${COMFY_DIR}/requirements.txt" || true
fi

# 3. Install fast HF transfer & optional comfy-kitchen support
${PIP} install --no-cache-dir -q "huggingface_hub[hf_transfer]" hf_transfer || true
${PIP} install --no-cache-dir -q comfy-kitchen || true

# 4. Install / update ComfyUI-StrataRing custom node
NODE_DIR="${COMFY_DIR}/custom_nodes/ComfyUI-StrataRing"
mkdir -p "${COMFY_DIR}/custom_nodes"
if [ -d "${NODE_DIR}/.git" ]; then
    echo "[StrataRing] Updating ComfyUI-StrataRing..."
    git -C "${NODE_DIR}" pull --ff-only || true
else
    echo "[StrataRing] Cloning ComfyUI-StrataRing (${STRATARING_BRANCH})..."
    git clone --depth 1 -b "${STRATARING_BRANCH}" "${STRATARING_REPO}" "${NODE_DIR}"
fi

# Ensure ComfyUI-Manager is present for convenient node management
MANAGER_DIR="${COMFY_DIR}/custom_nodes/ComfyUI-Manager"
if [ ! -d "${MANAGER_DIR}" ]; then
    git clone --depth 1 https://github.com/ltdrdata/ComfyUI-Manager.git "${MANAGER_DIR}" || true
fi

# 5. Copy SFW starter workflows into ComfyUI user workflows folder
WF_DEST="${COMFY_DIR}/user/default/workflows"
mkdir -p "${WF_DEST}"
cp -f "${NODE_DIR}"/workflows/*.json "${WF_DEST}/"
echo "[StrataRing] Installed starter workflows into ${WF_DEST}:"
ls -1 "${WF_DEST}"/0*_StrataRing_*.json || true

# 6. Download official SFW BF16 model weights for the selected preset
export HF_HUB_ENABLE_HF_TRANSFER=1
"${PY}" "${NODE_DIR}/deploy/download_models.py" \
    --models-dir "${COMFY_DIR}/models" \
    --preset "${STRATARING_PRESET}"

echo "======================================================================"
echo "  StrataRing provisioning complete!"
echo "  Open ComfyUI -> Workflows -> 01_StrataRing_Krea2_BF16.json"
echo "  More info: https://github.com/alexeyvolkoff/ComfyUI-StrataRing"
echo "======================================================================"
