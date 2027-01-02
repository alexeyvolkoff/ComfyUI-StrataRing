"""ComfyUI node & ModelPatcher lifecycle integration for StrataRing.

Place `StrataRing Offload` AFTER any `LoraLoader` nodes (right before `KSampler`).
"""
from __future__ import annotations

import logging
import time
import types
import uuid
import weakref
from typing import Any, Callable, Optional

import torch
import torch.nn as nn

from .ring_streamer import (
    StrataRingModuleList,
    inspect_homogeneous_module_list,
    release_pinned_host_cache,
)

logger = logging.getLogger("ComfyUI-StrataRing")

# Candidate DiT ModuleList attribute names across ComfyUI model families:
# - Krea 2 / Wan 2.1 & 2.2 / Anima / Cosmos / CogVideoX / PixArt -> blocks
# - Z-Image / Lumina 2 / Ideogram 4 / MiniMax                    -> layers
# - Flux / Chroma / HunyuanVideo / Hunyuan3D                     -> double_blocks, single_blocks
# - Qwen-Image                                                   -> transformer_blocks
# - SD3 / SD3.5                                                  -> joint_blocks
_CANDIDATE_BLOCK_ATTRS: tuple[str, ...] = (
    "blocks",
    "layers",
    "double_blocks",
    "single_blocks",
    "transformer_blocks",
    "joint_blocks",
)

# Weak cache keyed by diffusion_model -> {attr_name: StrataRingModuleList}
# Automatically releases pinned host slabs if ComfyUI unloads/GCs the model.
_DM_RING_CACHE: "weakref.WeakKeyDictionary[nn.Module, dict[str, StrataRingModuleList]]" = (
    weakref.WeakKeyDictionary()
)


def _rebind_closure_block_refs(
    obj: Any,
    orig_id_to_proxy: dict[int, Any],
    visited: set[int],
) -> int:
    """Recursively rebind closure cells referencing packed original blocks to live StrataRing proxies.

    Enables upstream block-replace patches such as ComfyUI's `Model Sparse Attention` (VSA /
    `make_h3_block_patch`) to work identically whether placed BEFORE or AFTER `StrataRing Offload`.
    """
    oid = id(obj)
    if oid in visited:
        return 0
    visited.add(oid)
    rebound = 0
    closure = getattr(obj, "__closure__", None)
    if closure:
        for cell in closure:
            try:
                val = cell.cell_contents
            except ValueError:
                continue
            proxy = orig_id_to_proxy.get(id(val))
            if proxy is not None:
                cell.cell_contents = proxy
                rebound += 1
            elif callable(val) and getattr(val, "__closure__", None):
                rebound += _rebind_closure_block_refs(val, orig_id_to_proxy, visited)
    return rebound


def _rebind_upstream_block_patches(
    model_patcher: Any,
    orig_id_to_proxy: dict[int, Any],
) -> int:
    if not orig_id_to_proxy:
        return 0
    topts = getattr(model_patcher, "model_options", {}).get("transformer_options")
    if not isinstance(topts, dict):
        return 0
    patches_replace = topts.get("patches_replace")
    if not isinstance(patches_replace, dict):
        return 0
    rebound = 0
    visited: set[int] = set()
    for group in patches_replace.values():
        if isinstance(group, dict):
            for fn in group.values():
                rebound += _rebind_closure_block_refs(fn, orig_id_to_proxy, visited)
    return rebound


def _install_soft_empty_cache_host_flush(mm: Any) -> None:
    """Idempotently hook ComfyUI's `soft_empty_cache()` so unloading models or clicking
    'Free model and node cache' also flushes PyTorch's CachingHostAllocator (`_host_emptyCache`).
    """
    orig_fn = getattr(mm, "soft_empty_cache", None)
    if orig_fn is None or getattr(orig_fn, "_strata_host_flush_wrapped", False):
        return

    def _wrapped_soft_empty_cache(*args: Any, **kwargs: Any) -> Any:
        res = orig_fn(*args, **kwargs)
        release_pinned_host_cache(run_gc=False)
        return res

    _wrapped_soft_empty_cache._strata_host_flush_wrapped = True  # type: ignore[attr-defined]
    mm.soft_empty_cache = _wrapped_soft_empty_cache


def _unload_before_packing(mm: Any, patcher: Any, dm: nn.Module) -> None:
    """Return a model that already ran without StrataRing to its clean, unpatched CPU state.

    ComfyUI keeps a loaded model between prompts. Packing it as is would copy weights that still
    have the earlier run's LoRAs merged in, and keep DynamicVRAM handles to freed GPU memory.
    """
    if _DM_RING_CACHE.get(dm):
        return
    loaded = [
        lm for lm in list(getattr(mm, "current_loaded_models", []))
        if getattr(lm.model, "model", None) is patcher.model
    ]
    if not loaded:
        return
    unload = getattr(mm, "unload_model_and_clones", None)
    if unload is not None:
        unload(patcher, unload_additional_models=False)
    else:
        for lm in loaded:
            lm.model_unload()
            if lm in mm.current_loaded_models:
                mm.current_loaded_models.remove(lm)
    logger.info("[StrataRing] Unloaded %s from an earlier run before packing it", type(dm).__name__)


def _discover_or_attach_rings(
    dm: nn.Module,
    device: torch.device,
    pin_mode: str = "register",
) -> tuple[dict[str, StrataRingModuleList], dict[int, Any]]:
    """Find or pack all qualifying homogeneous DiT ModuleLists on `diffusion_model`."""
    cached = _DM_RING_CACHE.get(dm)
    if cached:
        # Verify rings are still attached on `dm`
        if all(getattr(dm, attr, None) is ring for attr, ring in cached.items()):
            return cached, {}

    # Flush any previously evicted model's pinned slabs from PyTorch's CachingHostAllocator
    # BEFORE allocating new pinned slabs for this model (prevents RAM accumulation on model switch).
    release_pinned_host_cache(run_gc=True)

    rings: dict[str, StrataRingModuleList] = {}
    orig_id_to_proxy: dict[int, Any] = {}
    incomplete: set[str] = dm.__dict__.setdefault("_strata_incomplete_attrs", set())
    for attr in _CANDIDATE_BLOCK_ATTRS:
        obj = getattr(dm, attr, None)
        if isinstance(obj, StrataRingModuleList):
            rings[attr] = obj
            continue
        if isinstance(obj, nn.ModuleList):
            spec = inspect_homogeneous_module_list(obj, min_blocks=4, min_total_bytes=128 * 1024 * 1024)
            if spec is None:
                continue
            orig_ids = [id(b) for b in obj]
            try:
                ring = StrataRingModuleList(obj, device=device, enable_timing=True, pin_mode=pin_mode)
            except BaseException:
                incomplete.add(attr)  # blocks are packed destructively, so `dm` may now be incomplete
                raise
            incomplete.discard(attr)
            setattr(dm, attr, ring)
            rings[attr] = ring
            for oid, proxy in zip(orig_ids, ring._proxies):
                orig_id_to_proxy[oid] = proxy
            q_tag = " [quantized]" if ring.has_quantized_weights else ""
            dma_tag = "PINNED_DMA" if ring.is_pinned_dma else "UNPINNED"
            align_tag = ", 4KB-aligned" if ring.is_page_aligned else ""
            logger.info(
                f"[StrataRing] Packed {type(dm).__name__}.{attr}{q_tag}: "
                f"{len(ring)} x {ring.slab_bytes / (1024 ** 2):.1f} MB = {ring.total_gb:.2f} GB pinned RAM "
                f"[{dma_tag}{align_tag}, {ring.pin_method}] "
                f"(2-slot ring = {2 * ring.slab_bytes / (1024 ** 2):.1f} MB VRAM, packed in {ring.pack_s:.2f}s)",
            )

    if incomplete:
        raise RuntimeError(
            f"[StrataRing] An earlier error left {type(dm).__name__} incomplete in memory. "
            "Click 'Free model and node cache' in ComfyUI (or restart it), then run again."
        )
    if not rings:
        raise RuntimeError(
            f"[StrataRing] No compatible homogeneous DiT ModuleList found on {type(dm).__name__}."
        )

    _DM_RING_CACHE[dm] = rings
    return rings, orig_id_to_proxy


def _stage_patch_item_to_device(patch_item: tuple, device: torch.device) -> tuple:
    """Shallow-copy a ComfyUI patch tuple with small LoRA adapter tensors pre-staged on GPU.

    Eliminates per-block CPU->GPU LoRA transfers during sampling while using only
    ~20-100 MB VRAM total (freed on cleanup/detach).
    """
    strength, v, strength_model, offset, function = patch_item
    try:
        import comfy.weight_adapter as wa

        if isinstance(v, wa.WeightAdapterBase) and hasattr(v, "weights") and isinstance(v.weights, tuple):
            # Shallow clone adapter with GPU-resident weights tuple
            gpu_weights = tuple(
                t.to(device, non_blocking=True) if isinstance(t, torch.Tensor) else t
                for t in v.weights
            )
            adapter_copy = v.__class__.__new__(v.__class__)
            adapter_copy.__dict__.update(v.__dict__)
            adapter_copy.weights = gpu_weights
            return (strength, adapter_copy, strength_model, offset, function)
    except Exception:
        pass
    if isinstance(v, tuple) and len(v) >= 2 and isinstance(v[0], str) and isinstance(v[1], tuple):
        gpu_sub = tuple(
            t.to(device, non_blocking=True) if isinstance(t, torch.Tensor) else t
            for t in v[1]
        )
        return (strength, (v[0], gpu_sub) + v[2:], strength_model, offset, function)
    return patch_item


def _try_build_fast_lora_op(
    patch_item: tuple,
    device: torch.device,
    target_dtype: torch.dtype,
    stream_from_cpu: bool = False,
) -> Optional[Callable[[torch.Tensor], None]]:
    """Build a zero-allocation in-place cuBLAS `addmm_` op for standard low-rank LoRA patches.

    Computes `W = strength_model * W + (strength * alpha / rank) * (up @ down)` directly
    into the transient GPU ring-slab view with 0 bytes of temporary VRAM allocation and
    FP32 Tensor Core accumulation — avoiding ComfyUI's 192-384 MB FP32 scratch buffers
    per linear layer. When `stream_from_cpu=True` (used automatically for large LoRAs
    such as 1.8 GB video Turbo LoRAs), keeps `up`/`down` in pinned CPU RAM and streams
    only one layer's LoRA slice at a time (0 MB resident LoRA VRAM). Returns None for
    exotic adapters (DoRA/LoHa/LoKr/Tucker/custom fn) so the caller seamlessly falls back
    to `comfy.lora.calculate_weight`.
    """
    strength, v, strength_model, offset, function = patch_item
    if function is not None or target_dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return None

    weights_tuple = None
    if getattr(v, "name", None) == "lora" and hasattr(v, "weights") and isinstance(v.weights, tuple):
        weights_tuple = v.weights
    elif isinstance(v, tuple) and len(v) >= 2 and v[0] == "lora" and isinstance(v[1], tuple):
        weights_tuple = v[1]
    if weights_tuple is None or len(weights_tuple) < 2:
        return None

    up = weights_tuple[0]
    down = weights_tuple[1]
    alpha = weights_tuple[2] if len(weights_tuple) > 2 else None
    mid = weights_tuple[3] if len(weights_tuple) > 3 else None
    dora_scale = weights_tuple[4] if len(weights_tuple) > 4 else None
    reshape = weights_tuple[5] if len(weights_tuple) > 5 else None

    if mid is not None or dora_scale is not None or reshape is not None:
        return None
    if not isinstance(up, torch.Tensor) or not isinstance(down, torch.Tensor):
        return None

    rank = int(down.shape[0])
    if rank <= 0:
        return None
    if alpha is not None:
        alpha_val = float(alpha.item() if isinstance(alpha, torch.Tensor) else alpha)
        eff_scale = float(strength) * (alpha_val / float(rank))
    else:
        eff_scale = float(strength)
    beta = float(strength_model)

    if stream_from_cpu:
        up_cpu = up.detach().reshape(up.shape[0], -1).to(device="cpu", dtype=target_dtype).contiguous()
        down_cpu = down.detach().reshape(rank, -1).to(device="cpu", dtype=target_dtype).contiguous()
        if up_cpu.shape[1] != down_cpu.shape[0]:
            return None
        out_dim, in_dim = int(up_cpu.shape[0]), int(down_cpu.shape[1])
        try:
            up_cpu = up_cpu.pin_memory()
            down_cpu = down_cpu.pin_memory()
        except Exception:
            pass

        def _apply_streamed(weight_view: torch.Tensor) -> None:
            w = weight_view.narrow(offset[0], offset[1], offset[2]) if offset is not None else weight_view
            up_g = up_cpu.to(device=device, non_blocking=True)
            down_g = down_cpu.to(device=device, non_blocking=True)
            if w.shape[0] == out_dim and w.numel() == out_dim * in_dim:
                w.reshape(out_dim, in_dim).addmm_(up_g, down_g, beta=beta, alpha=eff_scale)
            else:
                w_2d = w.reshape(w.shape[0], -1)
                r_out = min(w_2d.shape[0], out_dim)
                r_in = min(w_2d.shape[1], in_dim)
                w_2d[:r_out, :r_in].addmm_(up_g[:r_out, :], down_g[:, :r_in], beta=beta, alpha=eff_scale)
            del up_g, down_g

        return _apply_streamed

    up_2d = up.detach().reshape(up.shape[0], -1).to(device=device, dtype=target_dtype, non_blocking=True).contiguous()
    down_2d = down.detach().reshape(rank, -1).to(device=device, dtype=target_dtype, non_blocking=True).contiguous()
    if up_2d.shape[1] != down_2d.shape[0]:
        return None
    out_dim, in_dim = int(up_2d.shape[0]), int(down_2d.shape[1])

    def _apply_fast(weight_view: torch.Tensor) -> None:
        w = weight_view.narrow(offset[0], offset[1], offset[2]) if offset is not None else weight_view
        if w.shape[0] == out_dim and w.numel() == out_dim * in_dim:
            w.reshape(out_dim, in_dim).addmm_(up_2d, down_2d, beta=beta, alpha=eff_scale)
        else:
            # Shape mismatch fallback (e.g. sliced/padded weight)
            w_2d = w.reshape(w.shape[0], -1)
            r_out = min(w_2d.shape[0], out_dim)
            r_in = min(w_2d.shape[1], in_dim)
            w_2d[:r_out, :r_in].addmm_(up_2d[:r_out, :], down_2d[:, :r_in], beta=beta, alpha=eff_scale)

    return _apply_fast


_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)


def _make_fp8_patch(
    ops: list[Callable[[torch.Tensor], None]],
    key: str,
    compute_dtype: torch.dtype,
) -> Callable[[torch.Tensor], None]:
    """Apply `ops` to a plain FP8 weight the same way ComfyUI's `patch_weight_to_device` does.

    PyTorch has no `addmm_` for float8, and doing LoRA math in FP8 would lose the delta,
    so the chain runs on a temporary `compute_dtype` copy and the result is written back
    with ComfyUI's per-key seeded stochastic rounding. Costs one transient copy of the
    layer weight per patched layer.
    """
    import comfy.float
    import comfy.utils

    seed = comfy.utils.string_to_seed(key)

    def _apply_fp8(weight_view: torch.Tensor) -> None:
        tmp = weight_view.to(compute_dtype)
        for op in ops:
            op(tmp)
        weight_view.copy_(comfy.float.stochastic_rounding(tmp, weight_view.dtype, seed=seed))

    return _apply_fp8


# How LoRAs are applied to plain (non-QuantizedTensor) FP8 weights (`fp8_lora_mode`):
#   "runtime" (default): apply the LoRA to the BF16/FP16 copy that ComfyUI's cast ops make during
#       forward (via `weight_function`, matching the QuantizedTensor path). The FP8 base weights
#       are never modified, avoiding the double-rounding grain/dithering of baking back into FP8.
#   "bake": legacy behavior - merge into the FP8 slot with stochastic rounding.
def _make_fp8_runtime_patch(
    ops: list[Callable[[torch.Tensor], None]],
    key: str,
    compute_dtype: torch.dtype,
    fp8_lora_mode: str = "runtime",
) -> Callable[[torch.Tensor], None]:
    """Return a patch for a plain FP8 weight that applies at cast time instead of baking into FP8.

    The returned callable is the legacy in-place baker (used when the layer has no ComfyUI
    `weight_function` hook, or with `fp8_lora_mode="bake"`). It carries `_strata_runtime`,
    a callable that receives the freshly cast compute-dtype weight from ComfyUI's
    `cast_bias_weight`, applies the LoRA in place, and returns it without touching the FP8 slot.
    """
    bake = _make_fp8_patch(ops, key, compute_dtype)
    if (fp8_lora_mode or "runtime").strip().lower() == "bake":
        return bake

    def _runtime(w: torch.Tensor) -> torch.Tensor:
        # `w` is the copy ComfyUI's cast_bias_weight made from the FP8 slot (copy=True when a
        # weight_function is present), so modifying it in place never touches the base slab.
        if w.dtype == compute_dtype:
            for op in ops:
                op(w)
            return w
        tmp = w.to(compute_dtype)
        for op in ops:
            op(tmp)
        return tmp.to(w.dtype)

    bake._strata_runtime = _runtime  # type: ignore[attr-defined]
    return bake


def _estimate_patch_bytes(raw_patches: dict[str, list], prefix: str) -> int:
    """Estimate total tensor bytes across all patches targeting `prefix`."""
    total = 0
    for key, patch_list in raw_patches.items():
        if not key.startswith(prefix) or not patch_list:
            continue
        for item in patch_list:
            v = item[1] if isinstance(item, tuple) and len(item) > 1 else None
            weights = getattr(v, "weights", None)
            if weights is None and isinstance(v, tuple) and len(v) >= 2 and isinstance(v[1], tuple):
                weights = v[1]
            if isinstance(weights, tuple):
                for t in weights:
                    if isinstance(t, torch.Tensor):
                        total += t.numel() * t.element_size()
            elif isinstance(v, torch.Tensor):
                total += v.numel() * v.element_size()
    return total


def _compile_layer_patch_fns(
    attr: str,
    ring: StrataRingModuleList,
    raw_patches: dict[str, list],
    device: torch.device,
    max_gpu_lora_mb: float = 256.0,
    fp8_lora_mode: str = "runtime",
) -> dict[int, list[tuple[str, Callable[[torch.Tensor], None]]]]:
    """Convert ComfyUI `patches` dict entries for `diffusion_model.<attr>.<i>.<param>`
    into fast per-layer GPU-slot patch callables.

    Small LoRAs (<= `max_gpu_lora_mb`) stay pre-staged on GPU for 0 ms transfer.
    Large LoRAs (e.g. 1.8 GB video Turbo LoRAs) stream per-layer from pinned CPU RAM
    for 0 MB resident LoRA VRAM.
    """
    import comfy.lora
    import comfy.model_management

    prefix = f"diffusion_model.{attr}."
    patch_bytes = _estimate_patch_bytes(raw_patches, prefix)
    stream_from_cpu = patch_bytes > int(max_gpu_lora_mb * 1024 * 1024)
    if stream_from_cpu:
        logger.info(
            f"[StrataRing] Streaming large LoRA per-layer from pinned RAM "
            f"({patch_bytes / (1024 ** 2):.0f} MB > {max_gpu_lora_mb:.0f} MB threshold -> 0 MB resident LoRA VRAM)",
        )

    compiled: dict[int, list[tuple[str, Callable[[torch.Tensor], None]]]] = {}

    for key, patch_list in raw_patches.items():
        if not key.startswith(prefix) or not patch_list:
            continue
        rest = key[len(prefix) :]
        dot = rest.find(".")
        if dot <= 0:
            continue
        try:
            layer_idx = int(rest[:dot])
        except ValueError:
            continue
        param_name = rest[dot + 1 :]
        entry = ring._entry_by_name.get(param_name)
        if entry is None:
            continue

        # Compile each patch in the chain: zero-alloc Tensor Core `addmm_` for standard LoRAs,
        # universal `comfy.lora.calculate_weight` fallback for exotic adapters (DoRA/LoHa/LoKr/diff).
        is_plain_fp8 = entry.quant is None and entry.dtype in _FP8_DTYPES
        if is_plain_fp8:
            target_dtype = comfy.model_management.lora_compute_dtype(device)
        else:
            target_dtype = entry.quant.orig_dtype if entry.quant is not None else entry.dtype
        ops: list[Callable[[torch.Tensor], None]] = []
        for p in patch_list:
            fast_op = _try_build_fast_lora_op(p, device, target_dtype, stream_from_cpu=stream_from_cpu)
            if fast_op is not None:
                ops.append(fast_op)
            else:
                staged_one = [p] if stream_from_cpu else [_stage_patch_item_to_device(p, device)]

                def _make_fallback(k: str, plist: list) -> Callable[[torch.Tensor], None]:
                    def _apply(weight_view: torch.Tensor) -> None:
                        patched = comfy.lora.calculate_weight(
                            plist,
                            weight_view,
                            k,
                            intermediate_dtype=weight_view.dtype,
                        )
                        if patched is not weight_view:
                            weight_view.copy_(patched)

                    return _apply

                ops.append(_make_fallback(key, staged_one))

        if is_plain_fp8 and ops:
            compiled.setdefault(layer_idx, []).append(
                (param_name, _make_fp8_runtime_patch(ops, key, target_dtype, fp8_lora_mode=fp8_lora_mode))
            )
        elif len(ops) == 1:
            compiled.setdefault(layer_idx, []).append((param_name, ops[0]))
        elif ops:
            def _make_chain(chain: list[Callable[[torch.Tensor], None]]) -> Callable[[torch.Tensor], None]:
                def _apply_chain(weight_view: torch.Tensor) -> None:
                    for op in chain:
                        op(weight_view)
                return _apply_chain

            compiled.setdefault(layer_idx, []).append((param_name, _make_chain(ops)))

    return compiled


_CHUNKED_LINEAR_CLS_CACHE: dict[tuple[type, int, int], type] = {}


def _make_chunked_linear_cls(base_cls: type, threshold_rows: int = 8192, chunk_rows: int = 4096) -> type:
    """Return a cached subclass of `base_cls` that chunks 2D sequence projections along dim 0
    when `seq_len > threshold_rows`. Bit-exact for BF16/FP8/INT8/INT8-ConvRot (all row-wise)
    and eliminates the 3-5 GB temporary INT32 + `torch.cat` VRAM spike inside `comfy_kitchen.int8_linear`
    on long MiniMax-H3 video clips (8s-15s HD) across both native Attention and RefKVCache replay."""
    if getattr(base_cls, "_strata_chunked_linear", False):
        return base_cls
    key = (base_cls, threshold_rows, chunk_rows)
    cached = _CHUNKED_LINEAR_CLS_CACHE.get(key)
    if cached is not None:
        return cached

    class _StrataChunkedLinear(base_cls):  # type: ignore[valid-type, misc]
        _strata_chunked_linear = True

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if not isinstance(x, torch.Tensor) or x.ndim != 2 or x.shape[0] <= threshold_rows:
                return super().forward(x)
            s = x.shape[0]
            first = super().forward(x[:chunk_rows])
            out = torch.empty((s, first.shape[-1]), device=first.device, dtype=first.dtype)
            out[:chunk_rows] = first
            del first
            for i in range(chunk_rows, s, chunk_rows):
                j = min(i + chunk_rows, s)
                out[i:j] = super().forward(x[i:j])
            return out

    _StrataChunkedLinear.__name__ = f"StrataChunked_{base_cls.__name__}"
    _CHUNKED_LINEAR_CLS_CACHE[key] = _StrataChunkedLinear
    return _StrataChunkedLinear


def _enable_chunked_proj_on_block(blk: Any, qkv_threshold: int = 8192, out_threshold: int = 12288, chunk_rows: int = 4096) -> int:
    """Attach deepcopy-safe chunked sequence projection subclasses to `blk.attn.qkv_proj` / `out_proj`."""
    attn = getattr(blk, "attn", None)
    if attn is None:
        return 0
    patched = 0
    for attr, thresh in (("qkv_proj", qkv_threshold), ("out_proj", out_threshold)):
        proj = getattr(attn, attr, None)
        if isinstance(proj, nn.Module) and not getattr(type(proj), "_strata_chunked_linear", False):
            try:
                proj.__class__ = _make_chunked_linear_cls(type(proj), threshold_rows=thresh, chunk_rows=chunk_rows)
                patched += 1
            except TypeError:
                pass
    return patched


def _install_chunked_proj_on_ring(ring: Any) -> int:
    """Attach chunked QKV/out_proj subclasses to a ring's blueprint, ping-pong slots, and resident blocks."""
    patched = 0
    bp = getattr(ring, "_blueprint_shell", None)
    if bp is not None:
        patched += _enable_chunked_proj_on_block(bp)
    for tmpl in getattr(ring, "_slot_templates", ()):
        patched += _enable_chunked_proj_on_block(tmpl)
    for rblk in getattr(ring, "_resident_blocks", {}).values():
        patched += _enable_chunked_proj_on_block(rblk)
    return patched


def _install_long_context_activation_savers(
    dm: nn.Module,
    rings: Optional[dict[str, StrataRingModuleList]] = None,
    chunk_size: int = 8192,
    activate_above: int = 12288,
) -> None:
    """Install bit-exact long-context activation VRAM savers for large video DiTs (MiniMax H3).

    Only activates on long video sequences (0 overhead for images and short clips):
    - Chunks token-wise SwiGLU MLP along the sequence dimension (`chunk_size=8192` when `seq_len > 12288`).
    - Chunks `attn.qkv_proj` (`> 8192`) and `attn.out_proj` (`> 12288`) in 4096-row slices so
      `comfy_kitchen.int8_linear` never allocates multi-GB temporary INT32 + `torch.cat` buffers
      (works in both native Attention and `ComfyUI-MiniMaxH3-Accelerator` `RefKVCache.replay_attn`).
    - Frees QKV buffer right after SDPA before `out_proj`.
    """
    if type(dm).__name__ != "MiniMaxH3Model":
        return

    # Always patch per-instance block shells (blueprint + active slots + resident blocks) on every load
    proj_patched = 0
    if rings:
        for ring in rings.values():
            proj_patched += _install_chunked_proj_on_ring(ring)

    try:
        from comfy.ldm.minimax import model as h3_model
        import comfy.model_management as mm
        from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention
    except Exception:
        return

    if getattr(h3_model, "_strata_long_ctx_installed", False):
        if proj_patched > 0:
            logger.info(
                f"[StrataRing] Attached chunked long-context QKV/out projections to {proj_patched} MiniMaxH3 shell modules"
            )
        return

    orig_mlp_fwd = h3_model.MLP.forward
    orig_attn_fwd = h3_model.Attention.forward

    def _chunked_mlp_forward(self: Any, x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] <= activate_above:
            return orig_mlp_fwd(self, x)
        out = torch.empty_like(x)
        for i in range(0, x.shape[0], chunk_size):
            j = min(i + chunk_size, x.shape[0])
            out[i:j] = orig_mlp_fwd(self, x[i:j])
        return out

    def _lowmem_attn_forward(
        self: Any,
        x: torch.Tensor,
        rope_freqs: Optional[torch.Tensor] = None,
        transformer_options: dict = {},
    ) -> torch.Tensor:
        if x.shape[0] <= activate_above:
            return orig_attn_fwd(self, x, rope_freqs=rope_freqs, transformer_options=transformer_options)
        s = x.shape[0]
        qkv = self.qkv_proj(x)
        q, k, v = qkv.split(self.heads * self.head_dim, dim=-1)
        del qkv
        v = v.view(s, self.heads, self.head_dim)
        if rope_freqs is not None:
            q = q.view(1, s, self.heads, self.head_dim)
            k = k.view(1, s, self.heads, self.head_dim)
            qw = mm.cast_to(self.q_norm.weight, device=x.device)
            kw = mm.cast_to(self.k_norm.weight, device=x.device)
            rot = rope_freqs.shape[-3] * 2
            if mm.in_training:
                q, k = h3_model.comfy.quant_ops.ck.rms_rope_split_half(
                    q, k, rope_freqs, qw, kw, epsilon=self.q_norm.eps, rot_dim=rot
                )
            else:
                h3_model.comfy.quant_ops.ck.rms_rope_split_half_(
                    q, k, rope_freqs, qw, kw, epsilon=self.q_norm.eps, rot_dim=rot
                )
            q = q[0]
            k = k[0]
        else:
            q = self.q_norm(q.view(s, self.heads, self.head_dim))
            k = self.k_norm(k.view(s, self.heads, self.head_dim))

        qt = AttentionTensorContainer(q.transpose(0, 1).unsqueeze(0))
        kt = AttentionTensorContainer(k.transpose(0, 1).unsqueeze(0))
        vt = AttentionTensorContainer(v.transpose(0, 1).unsqueeze(0))
        del q, k, v
        out = optimized_attention(
            qt, kt, vt, self.heads, mask=None, skip_reshape=True, transformer_options=transformer_options
        )
        del qt, kt, vt
        out = out.squeeze(0)
        res = self.out_proj(out)
        del out
        return res

    h3_model.MLP.forward = _chunked_mlp_forward
    h3_model.Attention.forward = _lowmem_attn_forward
    h3_model._strata_long_ctx_installed = True
    logger.info(
        f"[StrataRing] Enabled bit-exact long-context activation savers for MiniMaxH3Model "
        f"(chunked SwiGLU MLP [{chunk_size}] + chunked QKV/out_proj [4096] + early QKV free; {proj_patched} shell modules patched)",
    )


def _install_post_text_refiner_offload(dm: nn.Module, patcher_ref: "weakref.ReferenceType[Any]") -> None:
    """In pure_ring_min_vram mode, ask ComfyUI's ModelPatcher to release auxiliary GPU weights
    (e.g. MiniMax H3's 1.54 GB token_refiner) cleanly right after `preprocess_text_embeds()`."""
    if not hasattr(dm, "token_refiner") or not hasattr(dm, "preprocess_text_embeds"):
        return
    if getattr(dm, "_strata_refiner_offload_installed", False):
        dm._strata_active_patcher_ref = patcher_ref
        return

    # Use weakref + unbound class method to avoid creating a `dm -> closure -> dm` cycle
    orig_pte_fn = getattr(type(dm), "preprocess_text_embeds", None)
    if orig_pte_fn is None:
        return
    dm_ref = weakref.ref(dm)
    dm._strata_active_patcher_ref = patcher_ref

    def _pte_and_partially_unload(*args: Any, **kwargs: Any) -> Any:
        cur_dm = dm_ref()
        if cur_dm is None:
            return None
        out = orig_pte_fn(cur_dm, *args, **kwargs)
        p_ref = getattr(cur_dm, "_strata_active_patcher_ref", None)
        patcher = p_ref() if p_ref is not None else None
        if patcher is not None and getattr(patcher, "model_options", {}).get("_strata_min_vram_mode"):
            try:
                freed = patcher.partially_unload(patcher.offload_device, 2 * (1024 ** 3))
                if freed and freed > 0:
                    torch.cuda.empty_cache()
                    logger.info(
                        f"[StrataRing] Released auxiliary pre-loop weights ({freed / (1024 ** 2):.0f} MB VRAM) "
                        f"after preprocess_text_embeds",
                    )
            except Exception:
                pass
        return out

    dm.preprocess_text_embeds = _pte_and_partially_unload
    dm._strata_refiner_offload_installed = True


def _extract_ring_patches(
    model_patcher: Any,
    ring_attrs: tuple[str, ...],
) -> dict[str, list]:
    """Pop any weight patches targeting streamed blocks from `model_patcher.patches`.

    Preserves patches targeting non-streamed head/tail layers in `model_patcher.patches`
    so ComfyUI patches them normally onto GPU.
    """
    extracted: dict[str, list] = {}
    patches = getattr(model_patcher, "patches", None)
    if not patches:
        return extracted
    prefixes = tuple(f"diffusion_model.{a}." for a in ring_attrs)
    for key in list(patches.keys()):
        if key.startswith(prefixes):
            extracted[key] = patches.pop(key)
    return extracted


def _build_ring_key_set(rings: dict[str, StrataRingModuleList]) -> frozenset[str]:
    """Return the exact set of full state-dict keys managed by StrataRing slabs."""
    keys: set[str] = set()
    for attr, ring in rings.items():
        prefix = f"diffusion_model.{attr}."
        for idx in range(len(ring)):
            layer_prefix = f"{prefix}{idx}."
            for entry in ring._entries:
                keys.add(f"{layer_prefix}{entry.name}")
    return frozenset(keys)


def _merge_extracted_into_options(patcher: Any, extracted: dict[str, list]) -> dict[str, list]:
    """Merge extracted ring patches into `patcher.model_options['_strata_ring_patches']`."""
    saved = patcher.model_options.get("_strata_ring_patches")
    if not isinstance(saved, dict):
        saved = {}
        patcher.model_options["_strata_ring_patches"] = saved
    for k, plist in extracted.items():
        saved[k] = list(saved.get(k, [])) + list(plist)
    return saved


def _install_downstream_patcher_hooks(
    patcher: Any,
    ring_attrs: tuple[str, ...],
    ring_key_set: frozenset[str],
) -> None:
    """Install pre-load and `add_patches` wrappers on a ModelPatcher (and its clones).

    Fixes two ComfyUI failure modes when a LoRA node (e.g. `LoraLoader` or custom
    `MiniMax-H3 Turbo LoRA`) is placed AFTER `StrataRingOffload`:
    1. Standard `add_patches()` checks `if key in self.model.state_dict()` and would
       otherwise silently drop LoRA weights targeting packed StrataRing blocks.
    2. Custom LoRA nodes that insert `diffusion_model.<attr>.0.*` directly into
       `patcher.patches` would otherwise crash `ModelPatcher.load()` BEFORE
       `CallbacksMP.ON_LOAD` (`on_load_after`) runs.
    """
    if getattr(patcher, "_strata_downstream_hooks_installed", False):
        return
    patcher._strata_downstream_hooks_installed = True

    orig_add_patches = getattr(patcher, "add_patches", None)
    if callable(orig_add_patches):
        def _wrapped_add_patches(
            self_p: Any,
            patches: dict,
            strength_patch: float = 1.0,
            strength_model: float = 1.0,
        ) -> list:
            if not patches:
                return orig_add_patches(patches, strength_patch, strength_model)
            intercepted: set = set()
            remaining: dict = {}
            saved: Optional[dict[str, list]] = None
            weights_changed = False
            for k, patch in patches.items():
                offset = None
                function = None
                if isinstance(k, str):
                    key = k
                else:
                    key = k[0]
                    offset = k[1] if len(k) > 1 else None
                    function = k[2] if len(k) > 2 else None
                is_config = isinstance(patch, tuple) and len(patch) == 2 and patch[0] == "config"
                if not is_config and key in ring_key_set:
                    if saved is None:
                        cur = self_p.model_options.get("_strata_ring_patches")
                        saved = {sk: list(sv) for sk, sv in cur.items()} if isinstance(cur, dict) else {}
                        self_p.model_options["_strata_ring_patches"] = saved
                    cur_list = list(saved.get(key, []))
                    cur_list.append((strength_patch, patch, strength_model, offset, function))
                    saved[key] = cur_list
                    intercepted.add(k)
                    weights_changed = True
                else:
                    remaining[k] = patch

            applied = orig_add_patches(remaining, strength_patch, strength_model) if remaining else []
            if weights_changed:
                self_p.patches_uuid = uuid.uuid4()
            if not intercepted:
                return applied
            merged = list(applied or [])
            seen = set(merged)
            for k in intercepted:
                if k not in seen:
                    merged.append(k)
                    seen.add(k)
            return merged

        patcher.add_patches = types.MethodType(_wrapped_add_patches, patcher)

    orig_load = getattr(patcher, "load", None)
    if callable(orig_load):
        def _wrapped_load(self_p: Any, *args: Any, **kwargs: Any) -> Any:
            late = _extract_ring_patches(self_p, ring_attrs)
            if late:
                _merge_extracted_into_options(self_p, late)
            return orig_load(*args, **kwargs)

        patcher.load = types.MethodType(_wrapped_load, patcher)

    orig_patch_model = getattr(patcher, "patch_model", None)
    if callable(orig_patch_model):
        def _wrapped_patch_model(self_p: Any, *args: Any, **kwargs: Any) -> Any:
            late = _extract_ring_patches(self_p, ring_attrs)
            if late:
                _merge_extracted_into_options(self_p, late)
            return orig_patch_model(*args, **kwargs)

        patcher.patch_model = types.MethodType(_wrapped_patch_model, patcher)


class StrataRingOffload:
    """ComfyUI node that replaces heavy DiT block lists with a zero-stall 2-slot pinned ring buffer."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "model": ("MODEL",),
                "vram_cache_mode": (
                    ["auto_hybrid", "pure_ring_min_vram", "manual_gb"],
                    {
                        "default": "auto_hybrid",
                        "tooltip": (
                            "auto_hybrid: pins interleaved blocks in spare VRAM above headroom for maximum speed; "
                            "pure_ring_min_vram: strictly 2 GPU slabs (minimum VRAM, ~3.6 GB on Krea 2 / ~1.8 GB on Z-Image); "
                            "manual_gb: pin up to manual_cache_gb of interleaved blocks."
                        ),
                    },
                ),
                "manual_cache_gb": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 64.0,
                        "step": 0.5,
                        "tooltip": "Extra VRAM (GB) used to pin interleaved DiT blocks when vram_cache_mode = manual_gb.",
                    },
                ),
                "vram_headroom_gb": (
                    "FLOAT",
                    {
                        "default": 3.5,
                        "min": 1.0,
                        "max": 16.0,
                        "step": 0.5,
                        "tooltip": (
                            "VRAM headroom (GB) reserved for activations, attention, and VAE in auto_hybrid mode. "
                            "Video models (MiniMax, Wan, LTX, HunyuanVideo, CogVideo, Cosmos) use at least 8.0 GB; "
                            "pick pure_ring_min_vram for less."
                        ),
                    },
                ),
                "free_vram_after_sampling": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                            "Release GPU ring slabs right after KSampler finishes so VAE decode has maximum free VRAM. "
                            "Pinned host slabs stay warm in CPU RAM (0.00s repack on next prompt)."
                        ),
                    },
                ),
                "log_stats": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Log per-generation DMA hiding percentage, compute vs transfer time, and VRAM usage.",
                    },
                ),
            },
            "optional": {
                "pin_mode": (
                    ["register", "torch"],
                    {
                        "default": "register",
                        "tooltip": (
                            "Host RAM page-locking strategy: 'register' uses exact-size 4 KB-aligned cudaHostRegister / hipHostRegister "
                            "(saves 30-50% pinned RAM); 'torch' uses legacy PyTorch pin_memory=True."
                        ),
                    },
                ),
                "fp8_lora_mode": (
                    ["runtime", "bake"],
                    {
                        "default": "runtime",
                        "tooltip": (
                            "Plain FP8 checkpoint LoRA application: 'runtime' applies LoRA in compute dtype (BF16/FP32) "
                            "at cast time (avoids FP8 double-rounding grain); 'bake' merges in-place into FP8 slots."
                        ),
                    },
                ),
            },
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "apply"
    CATEGORY = "model_patches/memory"
    DESCRIPTION = (
        "Streams large DiT weights (BF16/FP16 and ComfyUI QuantizedTensor int8_convrot/fp8/nvfp4) "
        "through a zero-allocation 2-slot contiguous pinned ring buffer with cross-step PCIe lookahead. "
        "Place AFTER LoraLoader nodes and right before KSampler."
    )

    def apply(
        self,
        model: Any,
        vram_cache_mode: str = "auto_hybrid",
        manual_cache_gb: float = 0.0,
        vram_headroom_gb: float = 3.5,
        free_vram_after_sampling: bool = True,
        log_stats: bool = True,
        pin_mode: str = "register",
        fp8_lora_mode: str = "runtime",
    ) -> tuple[Any]:
        import comfy.model_management as mm
        from comfy.patcher_extension import CallbacksMP

        _install_soft_empty_cache_host_flush(mm)

        m = model.clone()
        dm = m.model.diffusion_model
        load_device = m.load_device if getattr(m.load_device, "type", "") == "cuda" else mm.get_torch_device()

        _unload_before_packing(mm, m, dm)
        rings, orig_id_to_proxy = _discover_or_attach_rings(dm, device=load_device, pin_mode=pin_mode)
        ring_attrs = tuple(rings.keys())

        # Wire ComfyUI interrupt checker onto every ring (responds within ~1 block on Cancel)
        for ring in rings.values():
            ring._check_interrupt = mm.throw_exception_if_processing_interrupted

        # Rebind any upstream block-replace closures (e.g. Model Sparse Attention / VSA placed
        # BEFORE StrataRingOffload) so they resolve dynamically to live GPU slots!
        rebound = _rebind_upstream_block_patches(m, orig_id_to_proxy)
        if rebound > 0:
            logger.info(
                f"[StrataRing] Rebound {rebound} upstream block-patch closure(s) (e.g. Model Sparse Attention / VSA) "
                f"to live StrataRing proxies"
            )

        # Bit-exact long-context activation VRAM savers (chunked MLP + chunked QKV/out_proj + early QKV free)
        _install_long_context_activation_savers(dm, rings=rings)
        m.model_options["_strata_min_vram_mode"] = (vram_cache_mode == "pure_ring_min_vram")
        _install_post_text_refiner_offload(dm, weakref.ref(m))

        # Extract any LoRA / weight patches targeting streamed blocks from this clone
        ring_key_set = _build_ring_key_set(rings)
        saved_patches = {
            k: list(v)
            for k, v in (m.model_options.get("_strata_ring_patches") or {}).items()
        }
        newly_extracted = _extract_ring_patches(m, ring_attrs)
        for k, plist in newly_extracted.items():
            saved_patches[k] = list(saved_patches.get(k, [])) + list(plist)
        m.model_options["_strata_ring_patches"] = saved_patches
        _install_downstream_patcher_hooks(m, ring_attrs, ring_key_set)

        # Tell ComfyUI's VRAM manager the true compact GPU size (head/tail + 2 ring slabs per ring)
        ring_min_vram = sum(2 * r.slab_bytes for r in rings.values())
        m.size = mm.module_size(m.model) + ring_min_vram
        # Ensure mixed-precision head/tail layers (e.g. FP32 `self.first` in Krea 2 BF16 under aimdo/DynamicVRAM)
        # always auto-cast to the activation dtype cleanly when full-loaded on GPU.
        m.force_cast_weights = True

        # Per-clone runtime state stored in closure
        state: dict[str, Any] = {
            "t_start": 0.0,
            "cpu_streamed_loras": {},
        }

        def _prepare_rings(patcher: Any, device: Optional[torch.device] = None) -> None:
            dev = device if (device is not None and device.type == "cuda") else load_device
            # Pull any LoRA attached downstream of StrataRingOffload (including direct `patcher.patches` mutations)
            cur_patches = patcher.model_options.get("_strata_ring_patches")
            if not isinstance(cur_patches, dict):
                cur_patches = {}
                patcher.model_options["_strata_ring_patches"] = cur_patches
            late_patches = _extract_ring_patches(patcher, ring_attrs)
            if late_patches:
                cur_patches = _merge_extracted_into_options(patcher, late_patches)
            cur_patch_fp = (
                patcher.patches_uuid,
                len(cur_patches),
                sum(len(v) for v in cur_patches.values()),
            )

            # Split VRAM budget across rings if a dual-stream model has >1 ModuleList
            n_rings = len(rings)
            effective_headroom_gb = float(vram_headroom_gb)
            if vram_cache_mode == "pure_ring_min_vram":
                per_ring_cache = 0.0
            elif vram_cache_mode == "manual_gb":
                per_ring_cache = max(0.0, float(manual_cache_gb)) / n_rings
            else:
                per_ring_cache = -1.0  # auto_hybrid
                dm_name_l = type(dm).__name__.lower()
                _VIDEO_MODEL_HINTS = ("minimax", "wan", "ltx", "hunyuanvideo", "cogvideo", "cosmos")
                if any(h in dm_name_l for h in _VIDEO_MODEL_HINTS) and effective_headroom_gb < 8.0:
                    if not state.get("logged_video_headroom"):
                        logger.info(
                            f"[StrataRing] Video model detected ({type(dm).__name__}): raising auto_hybrid "
                            f"headroom floor from {effective_headroom_gb:.1f} GB to 8.0 GB for video activations",
                        )
                        state["logged_video_headroom"] = True
                    effective_headroom_gb = 8.0

            for attr, ring in rings.items():
                # In auto_hybrid with >1 ring, reserve space for the other rings' 2 slabs too
                extra_other_rings_gb = sum(
                    2 * other.slab_bytes for a2, other in rings.items() if a2 != attr and not other._gpu_ready
                ) / (1024 ** 3)
                ring.ensure_gpu_ready(
                    device=dev,
                    cache_vram_gb=per_ring_cache,
                    vram_headroom_gb=effective_headroom_gb + extra_other_rings_gb,
                    enable_timing=bool(log_stats),
                )
                if ring._active_patch_fingerprint != cur_patch_fp or ring._resident_patched_fingerprint != cur_patch_fp:
                    # Use a tighter GPU-resident LoRA threshold on 8 GB GPUs so activations keep headroom
                    max_lora_mb = 512.0
                    try:
                        if dev.type == "cuda":
                            total_vram_gb = torch.cuda.get_device_properties(dev).total_memory / (1024 ** 3)
                            if total_vram_gb <= 9.5:
                                max_lora_mb = 256.0
                    except Exception:
                        pass
                    if cur_patches:
                        prefix = f"diffusion_model.{attr}."
                        patch_bytes = _estimate_patch_bytes(cur_patches, prefix)
                        state["cpu_streamed_loras"][attr] = patch_bytes > int(max_lora_mb * 1024 * 1024)
                        compiled = _compile_layer_patch_fns(
                            attr,
                            ring,
                            cur_patches,
                            dev,
                            max_gpu_lora_mb=max_lora_mb,
                            fp8_lora_mode=fp8_lora_mode,
                        )
                    else:
                        state["cpu_streamed_loras"][attr] = False
                        compiled = {}
                    ring.set_layer_patches(cur_patch_fp, compiled)

        def _on_load(patcher: Any, device_to: Any, *args: Any, **kwargs: Any) -> None:
            dev = device_to if isinstance(device_to, torch.device) and device_to.type == "cuda" else load_device
            _prepare_rings(patcher, device=dev)

        def _on_pre_run(patcher: Any) -> None:
            if hasattr(dm, "_strata_refiner_offload_installed"):
                dm._strata_active_patcher_ref = weakref.ref(patcher)
            _prepare_rings(patcher)
            for ring in rings.values():
                ring.reset_stats()
            state["t_start"] = time.perf_counter()

        def _on_cleanup(patcher: Any) -> None:
            wall_s = time.perf_counter() - state["t_start"] if state["t_start"] > 0 else 0.0
            if log_stats and wall_s > 0.0:
                for attr, ring in rings.items():
                    if ring._step_count > 0:
                        st = ring.get_stats(wall_s)
                        logger.info(
                            f"[StrataRing] {type(dm).__name__}.{attr}: "
                            f"{st['steps_executed']} steps in {wall_s:.2f}s | "
                            f"resident={st['resident_blocks']}/{st['num_layers']} | "
                            f"ring_VRAM={st.get('ring_vram_mb', 0):.0f} MB | "
                            f"DMA={st.get('avg_dma_ms', 0):.1f}ms vs compute={st.get('avg_compute_ms', 0):.1f}ms | "
                            f"hidden={st.get('hidden_dma_pct', 100.0):.1f}%",
                        )
            state["t_start"] = 0.0
            if free_vram_after_sampling:
                for attr, ring in rings.items():
                    # Keep CPU-streamed LoRA patch tables warm across KSampler calls (0 MB VRAM,
                    # avoids re-converting & re-pinning multi-GB LoRAs on every prompt in a batch).
                    # GPU-resident LoRAs are still cleared here so VAE decode gets 100% of VRAM.
                    if not state["cpu_streamed_loras"].get(attr, False):
                        ring.set_layer_patches(None, {})
                    ring.release_gpu()
                release_pinned_host_cache(run_gc=False)
            else:
                for ring in rings.values():
                    ring.reset_stream_state()

        def _on_detach(patcher: Any, unpatch_all: bool = True) -> None:
            for ring in rings.values():
                ring.set_layer_patches(None, {})
                ring.release_gpu()
            release_pinned_host_cache(run_gc=False)

        def _on_clone(orig_patcher: Any, new_patcher: Any) -> None:
            orig_saved = orig_patcher.model_options.get("_strata_ring_patches")
            if isinstance(orig_saved, dict):
                new_patcher.model_options["_strata_ring_patches"] = {
                    k: list(v) for k, v in orig_saved.items()
                }
            _install_downstream_patcher_hooks(new_patcher, ring_attrs, ring_key_set)

        # Replace any prior StrataRing callbacks cleanly on this clone
        for cb_type in (
            CallbacksMP.ON_CLONE,
            CallbacksMP.ON_LOAD,
            CallbacksMP.ON_PRE_RUN,
            CallbacksMP.ON_CLEANUP,
            CallbacksMP.ON_DETACH,
        ):
            m.remove_callbacks_with_key(cb_type, "strata_ring")

        m.add_callback_with_key(CallbacksMP.ON_CLONE, "strata_ring", _on_clone)
        m.add_callback_with_key(CallbacksMP.ON_LOAD, "strata_ring", _on_load)
        m.add_callback_with_key(CallbacksMP.ON_PRE_RUN, "strata_ring", _on_pre_run)
        m.add_callback_with_key(CallbacksMP.ON_CLEANUP, "strata_ring", _on_cleanup)
        m.add_callback_with_key(CallbacksMP.ON_DETACH, "strata_ring", _on_detach)

        return (m,)


NODE_CLASS_MAPPINGS = {
    "StrataRingOffload": StrataRingOffload,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "StrataRingOffload": "StrataRing Offload (Zero-Stall BF16)",
}
