# Cloud GPU Templates for ComfyUI-StrataRing (Vast.ai & RunPod)

Run full unquantized **26-40 GB BF16 DiT models** (`Krea 2 BF16`, `MiniMax H3 BF16`, `Z-Image Turbo BF16`) on affordable **12-16 GB cloud GPUs** (`RTX 4070 / 5070 / 3090 / L4`) with **64+ GB host RAM** for ~$0.15-$0.30/hr instead of $2.50+/hr H100s.

All templates ship strictly official open-weight **SFW** models from `Comfy-Org` and clean starter workflows (`01` through `04`).

---

## Model Presets (`STRATARING_PRESET`)

Set the environment variable `STRATARING_PRESET` (comma-separated values are supported, e.g. `krea2,zimage`):

| Preset | Models Downloaded (Official `Comfy-Org` SFW) | Disk Needed | Recommended RAM |
| --- | --- | ---: | ---: |
| `krea2` *(default)* | Krea 2 Turbo BF16 (26.3 GB) + Qwen3-VL-4B BF16 (8.9 GB) + Qwen Image VAE (0.25 GB) | ~36 GB | >= 48 GB |
| `zimage` | Z-Image Turbo BF16 (12.3 GB) + Qwen3-4B (8.0 GB) + Flux AE VAE (0.34 GB) | ~21 GB | >= 32 GB |
| `minimax_h3` | MiniMax H3 FL2VA Pruned BF16 (40.2 GB) + 8-step Turbo LoRA (2.0 GB) + Qwen3-VL-32B NVFP4-AWQ (15.7 GB) + Video & Audio VAEs (5.8 GB) | ~64 GB | >= 64 GB |
| `all` | All three presets above | ~120 GB | >= 64 GB |
| `none` | Workflows and StrataRing node only (bring your own models) | ~1 GB | >= 32 GB |

---

## Option 1: Vast.ai Template (`vastai/comfy` + Provisioning Script)

**1-Click Template Links:**
- Standalone ComfyUI + StrataRing (Krea 2 BF16): [Launch on Vast.ai](https://cloud.vast.ai/create/?template_id=43999bbbf869510555a01d7b6086f958&ref_id=935935)
- MiniMax H3 Video + Audio BF16 on 12 GB GPUs: [Launch on Vast.ai](https://cloud.vast.ai/create/?template_id=279d005288dbfb7c0678a1aaa15e3d10&ref_id=935935)
- `imagine.direct` BYO-GPU Render Node (`DIRECT_RENDER_NODE=1`, P2P WebRTC by LinkID): [Launch on Vast.ai](https://cloud.vast.ai/create/?template_id=68e43ddaf204bf95853392b4f85f1a59&ref_id=935935)

Using Vast.ai's official `vastai/comfy` base image gives fast cold boots and zero custom image maintenance. Verified end-to-end on a `$0.109/hr` **RTX 3060 12 GB** (`64 GB` RAM, `23.4 GB/s` PCIe): `<90s` cold provisioning + 35.5 GB download, `50.3s` per warm `1024x1280` 8-step Krea 2 BF16 render (`1,656 MB` ring VRAM, `85.5%` DMA hidden).

### Template Settings
- **Docker Image:** `vastai/comfy:latest`
- **Launch Mode:** Run interactive shell server / Vast Instance Portal (default for `vastai/comfy`)
- **Exposed Ports:** `8188` (ComfyUI HTTP)
- **Disk Space:** `80 GB` (for `krea2` or `zimage`) / `140 GB` (for `minimax_h3` or `all`)
- **Recommended Search Filter:**
  ```text
  gpu_ram>=12 cpu_ram>=64 disk_space>=80 pcie_bw>=10 rentable=true verified=true
  ```
- **Environment Variables:**
  ```text
  PROVISIONING_SCRIPT=https://raw.githubusercontent.com/alexeyvolkoff/ComfyUI-StrataRing/main/deploy/vast_provision.sh
  STRATARING_PRESET=krea2
  STRATARING_UPDATE_COMFY=1
  ```

### First Run
1. Launch an instance from the template and wait ~1-2 minutes for provisioning + model download (`hf_transfer`).
2. Open **ComfyUI** via the Vast.ai Instance Portal (`:8188`).
3. Open **Workflows -> `01_StrataRing_Krea2_BF16.json`** and click **Queue Prompt**.

---

## Option 2: RunPod Template (GHCR Container Image)

Built automatically via GitHub Actions from [Dockerfile](Dockerfile) to `ghcr.io/alexeyvolkoff/comfyui-strataring:latest`.

### Template Settings
- **Container Image:** `ghcr.io/alexeyvolkoff/comfyui-strataring:latest`
- **Container Disk:** `30 GB`
- **Volume Disk:** `80 GB` (`140 GB` for `minimax_h3` / `all`)
- **Volume Mount Path:** `/workspace`
- **Expose HTTP Ports:** `8188`
- **Environment Variables:**
  ```text
  STRATARING_PRESET=krea2
  STRATARING_BG_DOWNLOAD=1
  ```
- **Recommended GPUs:** Any 12-24 GB NVIDIA GPU (RTX 4070 / 4080 / 3090 / 4090 / L4 / A4000 / RTX 5070) on a host with **>= 64 GB RAM**.

### First Run
1. Deploy the Pod. Because `STRATARING_BG_DOWNLOAD=1`, ComfyUI on port `8188` comes online within ~10 seconds while model weights download into `/workspace/models` (check progress in `/workspace/strataring-download.log`).
2. Once download finishes, open **Workflows -> `01_StrataRing_Krea2_BF16.json`** and run.
3. All models and outputs persist on `/workspace` across Pod restarts.

---

## Hardware Tips for Best Streaming Speed
- **System RAM:** At least **48 GB** for Krea 2 BF16 and **64 GB** for MiniMax H3 BF16 (pinned host memory keeps blocks resident in RAM without disk swapping).
- **PCIe Bandwidth:** Prefer hosts with `>= 10 GB/s` PCIe H2D (`PCIe 4.0 x8/x16` or `PCIe 5.0`). StrataRing overlaps 92-99.5% of PCIe transfer behind GPU compute.
- **ComfyUI Flags:** Keep ComfyUI in its default memory mode. Do not pass `--highvram`.
