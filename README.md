# ComfyUI-StrataRing

**Run full-precision 26 GB BF16 DiT models (Krea 2, Z-Image, Flux, Wan, Qwen-Image) on 8–12 GB GPUs at near-native speed — without 4-bit quantization artifacts.**

Drop a single node (`StrataRing Offload`) right before `KSampler` to replace ComfyUI's per-tensor lowvram offloading with a **zero-allocation 2-slot contiguous pinned ring buffer** and **cross-step PCIe lookahead prefetch**.

---

## Why This Exists

When a full-precision BF16 DiT model (12–26+ GB) doesn't fit in an 8–12 GB GPU, users normally face two bad choices:

1. **4-bit quantization (NVFP4 / GGUF Q4)** — fits in VRAM, but often degrades micro-textures, faces, and LoRA fidelity ("the Temu version").
2. **Stock per-tensor offloading** — issues hundreds of small uncoalesced PCIe transfers and allocator calls per step, leaving the GPU starved waiting on the bus.

**StrataRing** fixes the data path instead of compressing the weights:

- **1 coalesced `cudaMemcpyAsync` per DiT block:** Packs every block's parameters and buffers into a single 256-byte-aligned contiguous pinned host slab.
- **2-slot ping-pong GPU arena (zero runtime `cudaMalloc`):** Pre-allocates only 2 GPU block slabs; compute runs on slot `i & 1` while the dedicated DMA stream prefetches block `(i + 1) % N` into slot `(i + 1) & 1`.
- **Cross-step lookahead prefetch:** While the last block of step `t` computes, block `0` of step `t + 1` is already arriving over PCIe — hiding **93–99% of PCIe transfer time** behind compute.
- **Auto-hybrid interleaved VRAM cache:** If your GPU has spare VRAM beyond activations/VAE headroom, StrataRing pins evenly interleaved blocks permanently on GPU so DMA gets 2× compute windows between transfers.
- **Immutable base slabs + instant LoRA switching:** Base weights stay 1× in pinned RAM (works on 32 GB RAM machines). LoRA patches are applied cleanly on GPU slots with exact parity — changing LoRA strength or swapping LoRAs takes milliseconds with zero repacking.

---

## Measured Results (RTX 5070 12 GB, PCIe Gen4 ~25 GB/s H2D, 8 steps)

| Model & Resolution | Mode | Weight Size | Sampling Time | Peak VRAM | PCIe DMA Hidden |
|---|---|---:|---:|---:|---:|
| **Krea 2 Turbo BF16 + Kate LoRA (0.8)**, `1024×1280` | Stock ComfyUI BF16 | 26.28 GB | 33.14 s | 10.25 GB | — |
| **Krea 2 Turbo NVFP4 + Kate LoRA (0.8)**, `1024×1280` | 4-bit Quant (no offload) | 7.67 GB | 21.93 s | 8.05 GB | — |
| **Krea 2 Turbo BF16 + Kate LoRA (0.8)**, `1024×1280` | **StrataRing Pure Ring** | **26.28 GB** | **21.09 s** | **3.62 GB** | **93.2%** |
| **Z-Image-Turbo BF16**, `1536×1536` | **StrataRing Pure Ring** | **12.31 GB** | **~11.6 s** | **~2.0 GB** | **99.5%** |

Bit-exact parity vs stock ComfyUI BF16 (`max_abs_diff = 0.0 / 255` on base BF16).

---

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/alexeyvolkoff/ComfyUI-StrataRing.git
```

No extra Python dependencies required — pure PyTorch + CUDA.

---

## Usage in ComfyUI

Insert **`StrataRing Offload (Zero-Stall BF16)`** (`model_patches/memory`) **after** any `LoraLoader` nodes and right before `KSampler`:

```
[UNETLoader / CheckpointLoader (BF16)] ──▶ [LoraLoader (optional)] ──▶ [StrataRing Offload] ──▶ [KSampler] ──▶ [VAEDecode]
```

### Node Parameters

| Parameter | Default | Description |
|---|---|---|
| `vram_cache_mode` | `auto_hybrid` | `auto_hybrid` pins interleaved blocks in spare VRAM above headroom; `pure_ring_min_vram` strictly uses 2 GPU slabs (lowest VRAM, ideal for 6–8 GB cards); `manual_gb` pins up to `manual_cache_gb`. |
| `manual_cache_gb` | `0.0` | Extra VRAM budget (GB) for interleaved resident blocks when `vram_cache_mode = manual_gb`. |
| `vram_headroom_gb` | `2.5` | VRAM kept free for activations, attention, and VAE in `auto_hybrid` mode. |
| `free_vram_after_sampling` | `True` | Frees GPU ring slabs immediately after `KSampler` finishes so VAE decode gets maximum VRAM. Pinned host slabs remain warm in CPU RAM (`0.00 s` repack on the next prompt). |
| `log_stats` | `True` | Prints a 1-line summary (`hidden_dma_pct`, compute vs DMA ms, resident blocks, ring VRAM) after sampling. |

### Supported Model Families

Automatically discovers any homogeneous plain-tensor BF16/FP16 DiT `ModuleList`:
- **Krea 2 / Krea 2 Turbo** (`blocks`)
- **Z-Image / Lumina 2** (`layers`)
- **Flux / Chroma / HunyuanVideo** (`double_blocks` + `single_blocks`)
- **Wan 2.1 / Wan 2.2 / Anima / Cosmos / CogVideoX** (`blocks`)
- **Qwen-Image** (`transformer_blocks`)

*(Note: StrataRing is designed for full-precision BF16/FP16 checkpoints. Quantized FP4/GGUF/BnB wrappers are intentionally skipped.)*

---

## Requirements & Notes

- **System RAM:** At least `model_size + 6 GB` free RAM to hold pinned host slabs (e.g. 32 GB RAM for 12–24 GB models; 48–64 GB RAM recommended for 26 GB Krea 2 BF16).
- **Zero-dependency core:** [`ring_streamer.py`](ring_streamer.py) has zero ComfyUI imports and can be reused directly in standalone PyTorch scripts.

## License

Apache-2.0
