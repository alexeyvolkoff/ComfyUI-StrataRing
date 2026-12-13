#!/usr/bin/env python3
"""
StrataRing Cloud Model Downloader (100% official open-weight Comfy-Org SFW presets).
Shared by Vast.ai provisioning (deploy/vast_provision.sh) and RunPod container startup (deploy/start.sh).

Environment variables:
  STRATARING_PRESET   Comma-separated presets: krea2 (default), zimage, minimax_h3, all, none
  HF_TOKEN            Optional Hugging Face token for faster rate limits
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import urllib.request
from pathlib import Path

# Every file below is an official SFW open-weight Comfy-Org / LightX2V release matching
# workflows/01..04 in ComfyUI-StrataRing verbatim.
PRESETS: dict[str, list[tuple[str, str, str, str]]] = {
    # (repo_id, hf_path, comfy_subdir, local_filename)
    "krea2": [
        ("Comfy-Org/Krea-2", "diffusion_models/krea2_turbo_bf16.safetensors", "diffusion_models", "krea2_turbo_bf16.safetensors"),
        ("Comfy-Org/Krea-2", "text_encoders/qwen3vl_4b_bf16.safetensors", "text_encoders", "qwen3vl_4b_bf16.safetensors"),
        ("Comfy-Org/Krea-2", "vae/qwen_image_vae.safetensors", "vae", "qwen_image_vae.safetensors"),
    ],
    "zimage": [
        ("Comfy-Org/Z-Image-Turbo", "split_files/diffusion_models/z_image_turbo_bf16.safetensors", "diffusion_models", "z_image_turbo_bf16.safetensors"),
        ("Comfy-Org/Z-Image-Turbo", "split_files/text_encoders/qwen_3_4b.safetensors", "text_encoders", "qwen_3_4b.safetensors"),
        ("Comfy-Org/Z-Image-Turbo", "split_files/vae/ae.safetensors", "vae", "ae.safetensors"),
    ],
    "minimax_h3": [
        ("Comfy-Org/MiniMax-H3", "diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors", "diffusion_models", "minimax_h3_fl2va_pruned_bf16.safetensors"),
        ("Comfy-Org/MiniMax-H3", "loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors", "loras", "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"),
        ("Comfy-Org/MiniMax-H3", "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "text_encoders", "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"),
        ("Comfy-Org/MiniMax-H3", "vae/minimax_h3_video_vae_fp16.safetensors", "vae", "minimax_h3_video_vae_fp16.safetensors"),
        ("Comfy-Org/MiniMax-H3", "vae/minimax_h3_audio_vae_fp32.safetensors", "vae", "minimax_h3_audio_vae_fp32.safetensors"),
    ],
}


def resolve_files(preset_spec: str) -> list[tuple[str, str, str, str]]:
    raw = [p.strip().lower() for p in (preset_spec or "krea2").split(",") if p.strip()]
    if not raw or "none" in raw or "off" in raw:
        return []
    keys = ["krea2", "zimage", "minimax_h3"] if "all" in raw else raw
    seen: set[tuple[str, str]] = set()
    files: list[tuple[str, str, str, str]] = []
    for k in keys:
        if k not in PRESETS:
            print(f"[StrataRing] Warning: unknown preset '{k}' (valid: {', '.join(PRESETS)}, all, none)", flush=True)
            continue
        for item in PRESETS[k]:
            key = (item[2], item[3])
            if key not in seen:
                seen.add(key)
                files.append(item)
    return files


def download_one(models_dir: Path, repo_id: str, hf_path: str, subdir: str, filename: str, token: str | None) -> None:
    target_dir = models_dir / subdir
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / filename
    if target.exists() and target.stat().st_size > 1_000_000:
        print(f"[StrataRing] [skip] {subdir}/{filename} already present ({target.stat().st_size / 1e9:.2f} GB)", flush=True)
        return

    print(f"[StrataRing] [pull] {repo_id}/{hf_path} -> {subdir}/{filename}", flush=True)
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    try:
        from huggingface_hub import hf_hub_download

        cached = hf_hub_download(
            repo_id=repo_id,
            filename=hf_path,
            token=token or None,
            local_dir=str(target_dir / ".hf_stage"),
        )
        shutil.move(cached, str(target))
        shutil.rmtree(target_dir / ".hf_stage", ignore_errors=True)
        print(f"[StrataRing] [ok]   {subdir}/{filename} ({target.stat().st_size / 1e9:.2f} GB)", flush=True)
        return
    except Exception as exc:
        print(f"[StrataRing] hf_hub_download fallback ({exc}), using direct HTTPS stream...", flush=True)

    url = f"https://huggingface.co/{repo_id}/resolve/main/{hf_path}"
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    tmp = target.with_suffix(target.suffix + ".part")
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as out:
        shutil.copyfileobj(resp, out, length=8 * 1024 * 1024)
    tmp.replace(target)
    print(f"[StrataRing] [ok]   {subdir}/{filename} ({target.stat().st_size / 1e9:.2f} GB)", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download official SFW BF16 model presets for ComfyUI-StrataRing.")
    parser.add_argument("--models-dir", required=True, help="Path to ComfyUI/models directory")
    parser.add_argument("--preset", default=os.environ.get("STRATARING_PRESET", "krea2"), help="krea2 | zimage | minimax_h3 | all | none")
    args = parser.parse_args()

    models_dir = Path(args.models_dir).resolve()
    files = resolve_files(args.preset)
    if not files:
        print(f"[StrataRing] STRATARING_PRESET={args.preset!r}: skipping model downloads.", flush=True)
        return 0

    token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip() or None
    print(f"[StrataRing] Syncing {len(files)} model file(s) for preset '{args.preset}' into {models_dir} ...", flush=True)
    for repo_id, hf_path, subdir, filename in files:
        download_one(models_dir, repo_id, hf_path, subdir, filename, token)
    print("[StrataRing] Model sync complete.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
