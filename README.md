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

## Measured Results (RTX 5070 12 GB, PCIe ~9.7 GB/s H2D, 8 steps, `1024×1280`)

Head-to-head on **Krea 2 Turbo BF16 (26.28 GB) + 224-key Kate LoRA (0.8)** in isolated ComfyUI runs (with ~5.3 GB VRAM occupied by background desktop/Ollama):

| Contender | Precision | Cold / Warm Sampling | Peak VRAM | PCIe DMA Hidden | Notes |
|---|---|---:|---:|---:|---|
| **Stock ComfyUI (`--async-offload 2`)** | Full BF16 (26.28 GB) | 37.20 s / 35.06 s | 5.12 GB | — | Per-tensor offload + FP32 `LowVramPatch` |
| **Stock ComfyUI (`DynamicVRAM / aimdo`)** | Full BF16 (26.28 GB) | *crashes* | — | — | `krea2 self.first`: BFloat16 vs Float mismatch |
| **`ComfyUI-JITBlockSwap` (`BlockSwapKrea2`)** | Full BF16 (26.28 GB) | *crashes / sync* | — | 0% (sync) | `non_blocking=False` + `cuda.synchronize()` per block; hit `cudaErrorInvalidValue` in `partially_load` |
| **4-bit NVFP4 Quant (no offload)** | 4-bit (7.67 GB) | 21.93 s | 8.05 GB | — | Visible quantization artifacts on faces/LoRA |
| **`ComfyUI-StrataRing` (Pure Ring)** | **Full BF16 (26.28 GB)** | **21.38 s / 20.80 s** | **3.83 GB** | **94.6%** | **1.69× faster than stock, faster than NVFP4, 0.003 s LoRA swap** |

Additional verification:
- **Z-Image-Turbo BF16 (`12.31 GB`, `1536×1536`):** `~11.6 s`, `~2.0 GB` VRAM, **99.5% DMA hidden**.
- **Bit-exact parity:** `max_abs_diff = 0.000000` (Base BF16 vs restored Base BF16 after attaching & removing 224-key LoRA).
- **Verified hardware DMA:** `cudaPointerGetAttributes` confirms `cudaMemoryTypeHost` (page-locked DMA, 4 KB page-aligned slabs, `0.23 ms` CPU launch for `828 MB` async copy).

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
