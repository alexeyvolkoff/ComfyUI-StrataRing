#!/usr/bin/env bash
# ==============================================================================
# ComfyUI-StrataRing Container Entrypoint (RunPod / Docker / Vast.ai)
# ==============================================================================
set -euo pipefail

COMFY_DIR="${COMFY_DIR:-/opt/ComfyUI}"
COMFY_PORT="${COMFY_PORT:-8188}"
WORKSPACE="${WORKSPACE:-/workspace}"
STRATARING_PRESET="${STRATARING_PRESET:-krea2}"
STRATARING_BG_DOWNLOAD="${STRATARING_BG_DOWNLOAD:-1}"
NODE_DIR="${COMFY_DIR}/custom_nodes/ComfyUI-StrataRing"

echo "======================================================================"
echo "  ComfyUI-StrataRing Container Startup"
echo "  Preset        : ${STRATARING_PRESET}"
echo "  BG download   : ${STRATARING_BG_DOWNLOAD}"
echo "  ComfyUI port  : ${COMFY_PORT}"
echo "======================================================================"

if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,pcie.link.gen.current,pcie.link.width.current --format=csv,noheader || true
fi
RAM_GB="$(awk '/MemTotal/ {printf "%.0f", $2/1024/1024}' /proc/meminfo 2>/dev/null || echo 0)"
echo "[StrataRing] Host System RAM: ${RAM_GB} GB"
if [ "${RAM_GB}" -gt 0 ] && [ "${RAM_GB}" -lt 48 ]; then
    echo "[StrataRing] WARNING: ${RAM_GB} GB host RAM detected. Full BF16 Krea 2 recommends >=48 GB RAM and MiniMax H3 recommends >=64 GB RAM."
fi

# Persist models, output, input, and workflows on /workspace when mounted (RunPod / Vast.ai)
if [ -d "${WORKSPACE}" ] && [ -w "${WORKSPACE}" ]; then
    mkdir -p "${WORKSPACE}/models" "${WORKSPACE}/output" "${WORKSPACE}/input" "${WORKSPACE}/workflows"
    for sub in diffusion_models text_encoders vae loras checkpoints; do
        mkdir -p "${WORKSPACE}/models/${sub}"
    done

    for dir in models output input; do
        if [ ! -L "${COMFY_DIR}/${dir}" ]; then
            if [ -d "${COMFY_DIR}/${dir}" ]; then
                cp -rn "${COMFY_DIR}/${dir}/." "${WORKSPACE}/${dir}/" 2>/dev/null || true
                rm -rf "${COMFY_DIR}/${dir}"
            fi
            ln -s "${WORKSPACE}/${dir}" "${COMFY_DIR}/${dir}"
        fi
    done

    mkdir -p "${COMFY_DIR}/user/default"
    if [ ! -L "${COMFY_DIR}/user/default/workflows" ]; then
        cp -rn "${NODE_DIR}"/workflows/*.json "${WORKSPACE}/workflows/" 2>/dev/null || true
        rm -rf "${COMFY_DIR}/user/default/workflows"
        ln -s "${WORKSPACE}/workflows" "${COMFY_DIR}/user/default/workflows"
    else
        cp -rn "${NODE_DIR}"/workflows/*.json "${WORKSPACE}/workflows/" 2>/dev/null || true
    fi
fi

# Download official SFW BF16 weights for the selected preset
DOWNLOAD_CMD=(python3 "${NODE_DIR}/deploy/download_models.py" --models-dir "${COMFY_DIR}/models" --preset "${STRATARING_PRESET}")
if [ "${STRATARING_PRESET}" != "none" ] && [ "${STRATARING_PRESET}" != "off" ]; then
    if [ "${STRATARING_BG_DOWNLOAD}" = "1" ]; then
        echo "[StrataRing] Starting model sync in background (ComfyUI UI becomes ready immediately; watch /workspace/strataring-download.log)..."
        LOG_FILE="${WORKSPACE}/strataring-download.log"
        [ -w "${WORKSPACE}" ] || LOG_FILE="/tmp/strataring-download.log"
        ("${DOWNLOAD_CMD[@]}" 2>&1 | tee -a "${LOG_FILE}") &
    else
        "${DOWNLOAD_CMD[@]}"
    fi
fi

# Launch ComfyUI on 0.0.0.0:${COMFY_PORT} (keep default memory mode; never pass --highvram with StrataRing)
cd "${COMFY_DIR}"
exec python3 main.py --listen 0.0.0.0 --port "${COMFY_PORT}" ${COMFY_EXTRA_ARGS:-}
