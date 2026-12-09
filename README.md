# ComfyUI-StrataRing

**Run full-precision 26 GB BF16 DiT models (Krea 2, Z-Image, Flux, Wan, Qwen-Image) on 8–12 GB GPUs at near-native speed — without 4-bit quantization artifacts.**

Drop a single node (`StrataRing Offload`) right before `KSampler` to replace per-tensor offloading with a **zero-allocation 2-slot contiguous 4 KB page-aligned pinned ring buffer**, **cross-step PCIe lookahead prefetch**, and **zero-allocation Tensor Core `addmm_` LoRA patching**.

*Inspired by [Strata](https://github.com/Niko1221/Strata) — applying tiered memory streaming and async lookahead to full-precision Diffusion Transformers in ComfyUI.*

![Krea 2 + Kate (0.8) — 1024×1280: NVFP4 (Left) vs Original 26.28 GB BF16 via Strata Ring-Buffer (Right)](assets/krea2_kate_1024x1280_nvfp4_vs_bf16.png)
*Krea 2 Turbo + Kate LoRA (0.8), `1024×1280`, identical prompt, seed (`77`), CLIP (`Qwen3-VL-4B`), sampler (`euler / simple`, 8 steps), and VAE, with unscaled `376×376` 1:1 native pixel crops. Left: 4-bit NVFP4 (`7.67 GB`, `21.93 s`, `8.05 GB` VRAM). Right: Original full-precision BF16 (`26.28 GB`) via StrataRing (`21.09 s`, `3.63 GB` peak VRAM, **93.0% DMA hidden**).*

---

## Why This Exists

When a full-precision BF16 DiT model (12–26+ GB) doesn't fit in an 8–12 GB GPU, users normally face two bad choices:

1. **4-bit quantization (NVFP4 / GGUF Q4)** — fits in VRAM, but degrades micro-textures, faces, and LoRA fidelity ("the Temu version").
2. **Per-tensor or synchronous block offloading** — issues dozens of fragmented PCIe transfers, FP32 scratch allocations, or per-block `cuda.synchronize()` stalls, leaving the GPU starved waiting on the bus.

Nothing magical here — **StrataRing** applies classic GPU systems engineering cleanly to ComfyUI DiT models:

- **1 coalesced `cudaMemcpyAsync` per DiT block:** Packs every block's parameters and buffers into a single 4 KB page-aligned, 256-byte-stride contiguous pinned host slab (`cudaMemoryTypeHost` / true hardware DMA).
- **2-slot ping-pong GPU arena (zero runtime `cudaMalloc`):** Pre-allocates only 2 GPU block slabs; compute runs on slot `i & 1` while the dedicated DMA stream prefetches block `(i + 1) % N` into slot `(i + 1) & 1`.
- **Cross-step lookahead prefetch:** While the last block of step `t` computes, block `0` of step `t + 1` is already arriving over PCIe (supports both even and odd block counts) — hiding **92–99.5% of PCIe transfer time** behind compute.
- **Zero-alloc Tensor Core `addmm_` LoRA patching on immutable base slabs:** Base weights stay 1× in pinned RAM (works on 32 GB RAM machines). Standard LoRA patches execute directly in-place on transient GPU slots via cuBLAS `addmm_` (**0 bytes** temporary FP32 VRAM, **0.003 s** LoRA swap without repacking, exact fallback to `comfy.lora.calculate_weight` for DoRA/LoHa/LoKr).
- **Auto-hybrid interleaved VRAM cache + ComfyUI DynamicVRAM compatibility:** Pins evenly interleaved blocks in spare VRAM above headroom when available, exposes zero-copy `_save_to_state_dict()` so ComfyUI `LoraLoader` works on cached models, and runs cleanly alongside ComfyUI's default `DynamicVRAM (comfy-aimdo)` without requiring `--disable-dynamic-vram`.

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

### Additional Live ComfyUI Verification
- **MiniMax H3 Video + Stereo Audio BF16 (`minimax_h3_fl2va_pruned_bf16`, `40.2 GB` + `1.82 GB` 4-step BF16 Turbo LoRA) on RTX 5070 12 GB (`pure_ring_min_vram`):**
  - `640×800`, 73 frames (`3.04 s` @ 24 fps + 32 kHz stereo AAC audio), 4 steps: **`45.55 s` sampling (`11.35 s/step`)**, **`1477 MB` ring VRAM (`6.43 GB` peak VRAM)**, **`91.7%` PCIe DMA hidden** (`78.5 ms` DMA vs `221.2 ms` compute), `+16.14 s` Video+Audio VAE decode.
  - `640×800`, 192 frames (`8.00 s` synchronized speech + audio), 4 steps: **`159.37 s` sampling (`39.78 s/step`)**, **`1477 MB` ring VRAM (`8.74 GB` peak VRAM)**, **`90.8%` PCIe DMA hidden** (`79.0 ms` DMA vs `789.6 ms` compute), `+33.49 s` VAE decode.
  - `768×960`, 362 frames (`15.08 s` native 768p synchronized speech + audio, ~77k tokens), 4 steps: **`794.9 s` sampling (`198.6 s/step`, stock node)**, **`1477 MB` ring VRAM (`9.12 GB` peak allocated / `9.90 GB` reserved VRAM)**, `79.4 ms` DMA vs `3884.0 ms` compute per layer, `+89.9 s` VAE decode. Enabled automatically by per-layer large-LoRA streaming (`0 MB` resident LoRA VRAM) and bit-exact long-context activation VRAM savers (chunked SwiGLU MLP + early QKV free when `seq_len > 16384`). Sample clip (with 0.95s local `ChatterboxVC` voice cleanup): [minimax_h3_bf16_kate_768x960_15s_chatterboxvc.mp4](assets/minimax_h3_bf16_kate_768x960_15s_chatterboxvc.mp4).
  - ![MiniMax H3 BF16 (40.2 GB) Video+Audio on RTX 5070 12 GB — 4-frame strip](assets/minimax_h3_bf16_kate_640x800_73f_strip.png)
- **Native `QuantizedTensor` streaming (`int8_convrot`, `fp8`, `mxfp8`, `nvfp4`, `w4a8`) on RTX 5070 12 GB:**
  - Live ComfyUI 8-step `1024×1024` on a `13.5 GB` INT8 (`TensorWiseINT8Layout`) model: **`10.24 s`** (`829 MB` ring VRAM, `2.66 GB` peak VRAM, native INT8 Tensor Core kernel) and **`17.04 s`** with a 224-key LoRA (`3.04 GB` peak VRAM, **98.8% DMA hidden**, `0.00 s` repack).
- **Live `comfyui.service` E2E (`DynamicVRAM` enabled, `1024×1280`, Krea 2 BF16 + Kate LoRA `0.8`, including VAE decode):**
  - Warm prompt end-to-end: **`21.70 s`** (`21.00 s` sampling, `ring_VRAM = 1656 MB`, **92.9% DMA hidden**).
- **Z-Image-Turbo BF16 (`12.31 GB`, `1536×1536`):** `~11.6 s`, `~2.0 GB` peak VRAM, **99.5% DMA hidden**.
- **Bit-exact parity:** `max_abs_diff = 0.000000` (Base BF16 vs restored Base BF16 after attaching & removing 224-key LoRA; verified across plain BF16, lazy `list(self.blocks)` prefetch-queue models, and `QuantizedTensor`).
- **Verified hardware DMA:** `cudaPointerGetAttributes` confirms `type=1 (cudaMemoryTypeHost / PINNED_DMA)`, 4 KB page-aligned slabs (`data_ptr() % 4096 == 0`), `0.23 ms` CPU launch overhead for an `828 MB` async copy (`89.3 ms` GPU Copy Engine transfer at `9.72 GB/s`).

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

Automatically discovers any homogeneous DiT `ModuleList` using **plain BF16/FP16/FP32 tensors** OR **ComfyUI `QuantizedTensor` containers** (`int8_convrot`, `fp8`, `mxfp8`, `nvfp4`, `w4a8`, `w4a4_convrot`), including models that use ComfyUI's `make_prefetch_queue(list(self.blocks))` pattern:
- **MiniMax H3 Video + Audio** (`blocks`) — verified live E2E on `40.2 GB` BF16
- **Krea 2 / Krea 2 Turbo** (`blocks`) — verified live E2E on `26.28 GB` BF16, `13.5 GB` INT8, and `7.67 GB` NVFP4
- **Z-Image / Lumina 2** (`layers`) — verified live E2E on `12.31 GB` BF16
- **LTX-2** (`transformer_blocks`, lazy prefetch-queue compatible)
- **Flux / Chroma / HunyuanVideo** (`double_blocks` + `single_blocks`)
- **Wan 2.1 / Wan 2.2 / Anima / Cosmos / CogVideoX** (`blocks`)
- **Qwen-Image** (`transformer_blocks`)

*(Note: Blocks are freed incrementally during slab packing to keep peak host RAM close to ~1× model size. External GGUF/bitsandbytes custom wrappers outside ComfyUI's `QuantizedTensor` are skipped.)*

---

## Requirements & Notes

- **System RAM:** At least `model_size + 6 GB` free RAM to hold pinned host slabs (e.g. 32 GB RAM for 12–24 GB models; 48–64 GB RAM recommended for 26 GB Krea 2 BF16).
- **Zero-dependency core:** [`ring_streamer.py`](ring_streamer.py) has zero ComfyUI imports and can be reused directly in standalone PyTorch scripts.

## Credits & Inspiration

- Inspired by [**Niko1221/Strata**](https://github.com/Niko1221/Strata) and its tiered streaming / lookahead memory philosophy.
- Built and verified as part of the [**Direct**](https://github.com/alexeyvolkoff/direct) local AI ecosystem.

## License

Apache-2.0
