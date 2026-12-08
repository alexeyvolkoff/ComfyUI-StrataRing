"""Zero-stall 2-slot contiguous pinned ring-buffer streamer for PyTorch DiT models.

Pure PyTorch + CUDA module with zero framework lock-in (ComfyUI integration lives
in `nodes.py`). Designed to stream full-precision (BF16/FP16) DiT weights whose
footprint exceeds GPU VRAM (e.g. 12–30 GB models on 8–12 GB GPUs) with near-100%
PCIe DMA hiding and bit-exact parity.

Key architectural properties:
  1. Contiguous 256-byte-aligned pinned host slabs: packs every DiT block's
     parameters and buffers into ONE pinned host buffer -> 1 coalesced
     `cudaMemcpyAsync` per block instead of 20–40 fragmented tensor copies.
  2. Pre-allocated 2-slot ping-pong GPU VRAM arena: zero `cudaMalloc`/`free`
     during sampling -> eliminates allocator fragmentation and stalls.
  3. Cross-step lookahead prefetch: while the last streamed block of step t
     computes, the first streamed block of step t+1 is already transferred over
     PCIe (handles both even and odd block counts via dynamic start-slot parity).
  4. Interleaved hybrid VRAM caching: when spare VRAM is available, pins evenly
     spaced blocks permanently on GPU so DMA gets 2x compute windows between
     streamed blocks.
  5. Immutable base host slabs + on-slot GPU LoRA patching: pinned host RAM
     never duplicates (1x model size even on 32 GB RAM machines), and switching
     LoRAs or strengths takes milliseconds without repacking.
  6. Safe GPU slab lifecycle: `release_gpu()` frees 100% of VRAM while keeping
     pinned host slabs warm in RAM for 0.00s startup on subsequent generations.
"""
from __future__ import annotations

import gc
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Optional

import torch
import torch.nn as nn


@dataclass(frozen=True)
class _SlabEntry:
    name: str
    shape: torch.Size
    dtype: torch.dtype
    offset: int
    nbytes: int
    is_param: bool


def _set_nested_tensor(
    module: nn.Module,
    qualname: str,
    new_tensor: torch.Tensor,
    is_param: bool,
) -> None:
    parts = qualname.split(".")
    parent = module
    for p in parts[:-1]:
        parent = getattr(parent, p)
    leaf = parts[-1]
    if is_param:
        old = getattr(parent, leaf)
        if isinstance(old, nn.Parameter):
            if old.requires_grad:
                old.requires_grad_(False)
            old.data = new_tensor
        else:
            setattr(parent, leaf, nn.Parameter(new_tensor, requires_grad=False))
    else:
        parent._buffers[leaf] = new_tensor


def _compute_interleaved_resident_indices(n_layers: int, num_resident: int) -> set[int]:
    """Select `num_resident` evenly interleaved block indices across [0, n_layers).

    Interleaving beats contiguous prefix caching because each GPU-resident block
    sits between streamed blocks, giving the DMA stream an extra compute window
    to hide PCIe transfers and jitter.
    """
    num_resident = max(0, min(num_resident, n_layers))
    if num_resident == 0:
        return set()
    if num_resident >= n_layers:
        return set(range(n_layers))
    # Leave block 0 streamed unless nearly everything fits so slot 0 priming stays uniform
    step = n_layers / num_resident
    indices: set[int] = set()
    for k in range(num_resident):
        idx = int(round((k + 0.5) * step)) % n_layers
        while idx in indices:
            idx = (idx + 1) % n_layers
        indices.add(idx)
    return indices


def inspect_homogeneous_module_list(
    blocks: nn.ModuleList,
    min_blocks: int = 4,
    min_total_bytes: int = 128 * 1024 * 1024,
) -> Optional[tuple[list[_SlabEntry], int, int]]:
    """Inspect whether `blocks` is a homogeneous DiT ModuleList suitable for slab streaming.

    Returns `(entries, slab_bytes, total_bytes)` if compatible, else `None`.
    All parameters/buffers must be plain `torch.Tensor` (no quantized subclass wrappers)
    with matching shapes and dtypes across blocks `0..N-1`.
    """
    n = len(blocks)
    if n < min_blocks:
        return None

    entries: list[_SlabEntry] = []
    offset = 0
    for name, p in blocks[0].named_parameters():
        if type(p.data) is not torch.Tensor:
            return None
        offset = (offset + 255) & ~255
        nbytes = p.numel() * p.element_size()
        entries.append(_SlabEntry(name, p.shape, p.dtype, offset, nbytes, True))
        offset += nbytes
    for name, b in blocks[0].named_buffers():
        if b is None:
            continue
        if type(b) is not torch.Tensor:
            return None
        offset = (offset + 255) & ~255
        nbytes = b.numel() * b.element_size()
        entries.append(_SlabEntry(name, b.shape, b.dtype, offset, nbytes, False))
        offset += nbytes

    if not entries:
        return None

    # Pad total slab size to OS 4 KB page boundary for clean page-locked DMA transfers
    slab_bytes = (offset + 4095) & ~4095
    total_bytes = slab_bytes * n
    if total_bytes < min_total_bytes:
        return None

    # Verify structural homogeneity across all N blocks
    for i in range(1, n):
        blk = blocks[i]
        p_map = dict(blk.named_parameters())
        b_map = dict(blk.named_buffers())
        if len(p_map) != sum(1 for e in entries if e.is_param):
            return None
        for e in entries:
            src = p_map.get(e.name) if e.is_param else b_map.get(e.name)
            if src is None:
                return None
            raw = src.data if e.is_param else src
            if type(raw) is not torch.Tensor or raw.shape != e.shape or raw.dtype != e.dtype:
                return None

    return entries, slab_bytes, total_bytes


class _RingBlockCallable:
    """Thin callable yielded by StrataRingModuleList.__iter__ / __getitem__."""

    __slots__ = ("_ring", "_slot", "_idx", "_is_resident")

    def __init__(self, ring: "StrataRingModuleList", slot: int, idx: int, is_resident: bool):
        self._ring = ring
        self._slot = slot
        self._idx = idx
        self._is_resident = is_resident

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self._is_resident:
            return self._ring._exec_resident(self._idx, args, kwargs)
        return self._ring._exec_streamed(self._slot, self._idx, args, kwargs)


class StrataRingModuleList(nn.Module):
    """Drop-in replacement for a DiT's homogeneous `nn.ModuleList`.

    All GPU slabs, pinned host slabs, and template block shells are intentionally
    kept outside PyTorch's `_modules` / `_parameters` / `_buffers` registries so
    host frameworks (like ComfyUI's ModelPatcher) manage small head/tail layers
    normally while leaving the streaming ring completely untouched.
    """

    def __init__(
        self,
        orig_blocks: nn.ModuleList,
        device: str | torch.device = "cuda",
        enable_timing: bool = True,
    ):
        super().__init__()
        spec = inspect_homogeneous_module_list(orig_blocks, min_blocks=2, min_total_bytes=0)
        if spec is None:
            raise TypeError("orig_blocks is not a homogeneous plain-tensor ModuleList")
        entries, slab_bytes, total_bytes = spec

        self._n_layers: int = len(orig_blocks)
        self._device: torch.device = torch.device(device)
        self._enable_timing: bool = enable_timing
        self._entries: list[_SlabEntry] = entries
        self._entry_by_name: dict[str, _SlabEntry] = {e.name: e for e in entries}
        self.slab_bytes: int = slab_bytes
        self.total_bytes: int = total_bytes
        self.total_gb: float = total_bytes / 1e9

        # 1. Pack all N blocks into immutable 256-byte-aligned pinned host slabs
        t0 = time.perf_counter()
        self._host_slabs: list[torch.Tensor] = []
        for i in range(self._n_layers):
            blk = orig_blocks[i]
            p_map = dict(blk.named_parameters())
            b_map = dict(blk.named_buffers())
            slab = torch.empty(self.slab_bytes, dtype=torch.uint8, pin_memory=True)
            for e in self._entries:
                src = p_map[e.name].data if e.is_param else b_map[e.name]
                slab[e.offset : e.offset + e.nbytes].view(e.dtype).view(e.shape).copy_(
                    src.detach().cpu()
                )
            self._host_slabs.append(slab)
        self.pack_s: float = time.perf_counter() - t0

        # 2. Keep lightweight template block shells (orig_blocks[0..1]) with empty
        #    meta/dummy tensors until GPU arena is allocated on demand.
        #    We also keep a clean CPU blueprint shell (orig_blocks[0]) so resident
        #    blocks can be deep-copied cleanly without copying weights.
        self._slot_templates: list[nn.Module] = [orig_blocks[0], orig_blocks[1]]
        for blk in self._slot_templates:
            for e in self._entries:
                _set_nested_tensor(blk, e.name, torch.empty(0, dtype=e.dtype), is_param=e.is_param)

        # Free all original unpinned block weights immediately (RAM stays at 1x model size)
        for i in range(self._n_layers - 1, -1, -1):
            del orig_blocks[i]
        gc.collect()

        # 3. GPU arena state (allocated lazily by `ensure_gpu_ready()`)
        self._gpu_ready: bool = False
        self._dev_slabs: list[torch.Tensor] = []
        self._resident_indices: set[int] = set()
        self._resident_slabs: dict[int, torch.Tensor] = {}
        self._resident_blocks: dict[int, nn.Module] = {}
        self._stream_order: list[int] = list(range(self._n_layers))
        self._stream_pos: dict[int, int] = {i: i for i in range(self._n_layers)}

        # Dedicated DMA stream + ping-pong CUDA events
        self._dma_stream: Optional[torch.cuda.Stream] = None
        self._dma_done: list[torch.cuda.Event] = []
        self._comp_done: list[torch.cuda.Event] = []
        self._slot_loaded_idx: list[int] = [-1, -1]
        self._slot_patched: list[bool] = [False, False]
        self._start_slot: int = 0
        self._initialized_events: bool = False

        # Active per-block GPU patch hooks: layer_idx -> list[(entry, patch_fn)]
        # patch_fn(weight_view: torch.Tensor) -> None (mutates transient GPU slab view in-place)
        self._active_patch_fingerprint: Any = None
        self._layer_patch_fns: dict[int, list[tuple[_SlabEntry, Callable[[torch.Tensor], None]]]] = {}
        self._resident_patched_fingerprint: Any = None

        # Telemetry accumulators
        self._step_count: int = 0
        self._comp_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        self._dma_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []

    def __len__(self) -> int:
        return self._n_layers

    def _save_to_state_dict(
        self,
        destination: dict[str, torch.Tensor],
        prefix: str,
        keep_vars: bool,
    ) -> None:
        """Expose zero-copy CPU views into immutable host slabs for `state_dict()` callers.

        This allows ComfyUI's `model_lora_keys_unet()` and `ModelPatcher.add_patches()` to
        discover and attach LoRAs to cached models even AFTER StrataRing has already packed
        the transformer blocks, while `named_parameters()` / `_load_list()` remain empty so
        ComfyUI never tries to move the 20+ GB blocks to GPU.
        """
        for i, slab in enumerate(self._host_slabs):
            p_idx = f"{prefix}{i}."
            for e in self._entries:
                destination[p_idx + e.name] = slab[e.offset : e.offset + e.nbytes].view(e.dtype).view(e.shape)

    @property
    def num_resident_blocks(self) -> int:
        return len(self._resident_indices)

    @property
    def active_vram_bytes(self) -> int:
        if not self._gpu_ready:
            return 0
        return (len(self._dev_slabs) + len(self._resident_slabs)) * self.slab_bytes

    def estimate_vram_bytes(self, num_resident: int = 0) -> int:
        num_resident = max(0, min(num_resident, self._n_layers))
        n_streamed = self._n_layers - num_resident
        n_ring_slots = min(2, n_streamed)
        return (n_ring_slots + num_resident) * self.slab_bytes

    def _clone_shell_for_slab(self, slab: torch.Tensor) -> nn.Module:
        import copy

        # Shallow-copy module hierarchy with tiny 1-byte dummy tensors, then rebind views
        shell = copy.deepcopy(self._slot_templates[0])
        for e in self._entries:
            view = slab[e.offset : e.offset + e.nbytes].view(e.dtype).view(e.shape)
            _set_nested_tensor(shell, e.name, view, is_param=e.is_param)
        return shell

    def _bind_template(self, slot: int, slab: torch.Tensor) -> None:
        blk = self._slot_templates[slot]
        for e in self._entries:
            view = slab[e.offset : e.offset + e.nbytes].view(e.dtype).view(e.shape)
            _set_nested_tensor(blk, e.name, view, is_param=e.is_param)

    def ensure_gpu_ready(
        self,
        device: Optional[str | torch.device] = None,
        cache_vram_gb: float = 0.0,
        vram_headroom_gb: float = 2.5,
        enable_timing: Optional[bool] = None,
    ) -> int:
        """Allocate the 2-slot GPU ring arena and optional interleaved resident slabs.

        Args:
            device: Target CUDA device (defaults to init device).
            cache_vram_gb:
                `0.0`  -> pure 2-slot streaming (minimum VRAM).
                `> 0`  -> pin up to `floor(cache_vram_gb / slab_gb)` interleaved blocks in VRAM.
                `< 0`  -> auto-hybrid: use spare free VRAM above `2 * slab + vram_headroom_gb`.
            vram_headroom_gb: VRAM reserved for activations, attention, and VAE in auto mode.
            enable_timing: Optional override for CUDA event profiling.

        Returns:
            Number of GPU-resident blocks allocated.
        """
        if device is not None:
            new_dev = torch.device(device)
            if new_dev != self._device and self._gpu_ready:
                self.release_gpu()
            self._device = new_dev
        if enable_timing is not None:
            self._enable_timing = enable_timing

        # Determine target resident block count
        target_resident = 0
        if cache_vram_gb < 0.0:
            # Auto-hybrid: inspect free VRAM on target device (including PyTorch's unused cached reserve)
            free_bytes, _ = torch.cuda.mem_get_info(self._device)
            cached_unused = max(
                0,
                torch.cuda.memory_reserved(self._device) - torch.cuda.memory_allocated(self._device),
            )
            effective_free = free_bytes + cached_unused + self.active_vram_bytes
            base_needed = 2 * self.slab_bytes + int(vram_headroom_gb * (1024 ** 3))
            spare = max(0, effective_free - base_needed)
            target_resident = min(self._n_layers, int(spare // self.slab_bytes))
            # If all blocks except 1 fit, check whether all N fit (saves a ring slot!)
            if target_resident == self._n_layers - 1:
                if effective_free >= self._n_layers * self.slab_bytes + int(vram_headroom_gb * (1024 ** 3)):
                    target_resident = self._n_layers
        elif cache_vram_gb > 0.0:
            budget_bytes = int(cache_vram_gb * (1024 ** 3))
            # Safety cap against actual free VRAM so manual_gb never OOMs
            free_bytes, _ = torch.cuda.mem_get_info(self._device)
            cached_unused = max(
                0,
                torch.cuda.memory_reserved(self._device) - torch.cuda.memory_allocated(self._device),
            )
            effective_free = free_bytes + cached_unused + self.active_vram_bytes
            safety_headroom = int(max(1.5, min(vram_headroom_gb, 2.0)) * (1024 ** 3))
            max_safe_spare = max(0, effective_free - (2 * self.slab_bytes + safety_headroom))
            safe_budget = min(budget_bytes, max_safe_spare)
            target_resident = min(self._n_layers, int(safe_budget // self.slab_bytes))

        # Fast path: already allocated with identical resident count
        if self._gpu_ready and len(self._resident_indices) == target_resident:
            return target_resident

        # Reconfigure cleanly if changing resident count
        if self._gpu_ready:
            self.release_gpu()

        self._resident_indices = _compute_interleaved_resident_indices(self._n_layers, target_resident)
        self._stream_order = [i for i in range(self._n_layers) if i not in self._resident_indices]
        self._stream_pos = {idx: k for k, idx in enumerate(self._stream_order)}

        # Allocate ring slots (0 if all resident, 1 if 1 streamed, 2 otherwise)
        n_slots = min(2, len(self._stream_order))
        self._dev_slabs = [
            torch.empty(self.slab_bytes, dtype=torch.uint8, device=self._device)
            for _ in range(n_slots)
        ]
        for slot in range(n_slots):
            self._bind_template(slot, self._dev_slabs[slot])

        # Allocate and populate interleaved resident GPU slabs
        self._resident_slabs = {}
        self._resident_blocks = {}
        for idx in sorted(self._resident_indices):
            r_slab = torch.empty(self.slab_bytes, dtype=torch.uint8, device=self._device)
            r_slab.copy_(self._host_slabs[idx], non_blocking=False)
            self._resident_slabs[idx] = r_slab
            self._resident_blocks[idx] = self._clone_shell_for_slab(r_slab)

        self._dma_stream = torch.cuda.Stream(device=self._device)
        self._dma_done = [torch.cuda.Event() for _ in range(max(n_slots, 1))]
        self._comp_done = [torch.cuda.Event() for _ in range(max(n_slots, 1))]
        self._slot_loaded_idx = [-1] * max(n_slots, 1)
        self._slot_patched = [False] * max(n_slots, 1)
        self._start_slot = 0
        self._initialized_events = False
        self._resident_patched_fingerprint = None
        self._gpu_ready = True

        # Re-apply active patches to freshly allocated resident slabs if any
        if self._layer_patch_fns:
            self._sync_resident_patches()

        return len(self._resident_indices)

    def release_gpu(self) -> None:
        """Free all GPU VRAM slabs while keeping pinned host slabs warm in CPU RAM."""
        if not self._gpu_ready:
            return
        try:
            torch.cuda.synchronize(self._device)
        except Exception:
            pass
        for blk in self._slot_templates:
            for e in self._entries:
                _set_nested_tensor(blk, e.name, torch.empty(0, dtype=e.dtype), is_param=e.is_param)
        self._dev_slabs = []
        self._resident_slabs.clear()
        self._resident_blocks.clear()
        self._resident_indices.clear()
        self._dma_done = []
        self._comp_done = []
        self._dma_stream = None
        self._slot_loaded_idx = [-1, -1]
        self._slot_patched = [False, False]
        self._start_slot = 0
        self._initialized_events = False
        self._resident_patched_fingerprint = None
        self._gpu_ready = False
        self._comp_events.clear()
        self._dma_events.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def release_all(self) -> None:
        """Free both GPU VRAM slabs and pinned host slabs."""
        self.release_gpu()
        self._host_slabs = []
        self._layer_patch_fns.clear()
        self._active_patch_fingerprint = None
        gc.collect()

    def set_layer_patches(
        self,
        fingerprint: Any,
        layer_patch_fns: dict[int, list[tuple[str, Callable[[torch.Tensor], None]]]],
    ) -> None:
        """Bind active per-layer GPU patch callables (e.g. LoRAs) without mutating base host slabs.

        Args:
            fingerprint: Hashable identity for the current patch configuration (e.g. `patches_uuid`).
            layer_patch_fns: Mapping `layer_idx -> [(param_name, fn(weight_view))]`.
        """
        if fingerprint == self._active_patch_fingerprint and self._resident_patched_fingerprint == fingerprint:
            return

        resolved: dict[int, list[tuple[_SlabEntry, Callable[[torch.Tensor], None]]]] = {}
        for idx, items in layer_patch_fns.items():
            resolved_items: list[tuple[_SlabEntry, Callable[[torch.Tensor], None]]] = []
            for param_name, fn in items:
                entry = self._entry_by_name.get(param_name)
                if entry is not None:
                    resolved_items.append((entry, fn))
            if resolved_items:
                resolved[idx] = resolved_items

        self._layer_patch_fns = resolved
        self._active_patch_fingerprint = fingerprint
        # Invalidate any already-prefetched streamed slot so it gets freshly patched
        self._slot_loaded_idx = [-1] * len(self._slot_loaded_idx)
        self._slot_patched = [False] * len(self._slot_patched)
        if self._gpu_ready:
            self._sync_resident_patches()

    def _sync_resident_patches(self) -> None:
        """Refresh GPU-resident blocks from immutable base host slabs + active patches."""
        if not self._resident_slabs:
            self._resident_patched_fingerprint = self._active_patch_fingerprint
            return
        with torch.inference_mode():
            for idx, r_slab in self._resident_slabs.items():
                r_slab.copy_(self._host_slabs[idx], non_blocking=False)
                patch_list = self._layer_patch_fns.get(idx)
                if patch_list:
                    for entry, fn in patch_list:
                        view = r_slab[entry.offset : entry.offset + entry.nbytes].view(entry.dtype).view(entry.shape)
                        fn(view)
        self._resident_patched_fingerprint = self._active_patch_fingerprint

    def reset_stats(self) -> None:
        self._step_count = 0
        self._comp_events.clear()
        self._dma_events.clear()

    def _enqueue_prefetch(self, slot: int, layer_idx: int) -> None:
        assert self._dma_stream is not None
        with torch.cuda.stream(self._dma_stream):
            self._dma_stream.wait_event(self._comp_done[slot])
            if self._enable_timing:
                ds = torch.cuda.Event(enable_timing=True)
                de = torch.cuda.Event(enable_timing=True)
                ds.record(self._dma_stream)
                self._dev_slabs[slot].copy_(self._host_slabs[layer_idx], non_blocking=True)
                de.record(self._dma_stream)
                self._dma_events.append((ds, de))
            else:
                self._dev_slabs[slot].copy_(self._host_slabs[layer_idx], non_blocking=True)
            self._dma_done[slot].record(self._dma_stream)
        self._slot_loaded_idx[slot] = layer_idx
        self._slot_patched[slot] = False

    def _apply_slot_patches(self, slot: int, layer_idx: int) -> None:
        if self._slot_patched[slot]:
            return
        patch_list = self._layer_patch_fns.get(layer_idx)
        self._slot_patched[slot] = True
        if not patch_list:
            return
        slab = self._dev_slabs[slot]
        with torch.inference_mode():
            for entry, fn in patch_list:
                view = slab[entry.offset : entry.offset + entry.nbytes].view(entry.dtype).view(entry.shape)
                fn(view)

    def __getitem__(self, idx: int) -> _RingBlockCallable:
        """Support indexed access `blocks[i](...)` in addition to `for b in blocks:`."""
        if idx < 0:
            idx += self._n_layers
        if idx < 0 or idx >= self._n_layers:
            raise IndexError(idx)
        if not self._gpu_ready:
            self.ensure_gpu_ready()
        if idx in self._resident_indices:
            return _RingBlockCallable(self, -1, idx, is_resident=True)
        compute_stream = torch.cuda.current_stream(self._device)
        if not self._initialized_events:
            for ev in self._comp_done:
                ev.record(compute_stream)
            self._initialized_events = True
        k = self._stream_pos[idx]
        m = len(self._stream_order)
        if m == 1:
            if self._slot_loaded_idx[0] != idx:
                self._enqueue_prefetch(0, idx)
            compute_stream.wait_event(self._dma_done[0])
            return _RingBlockCallable(self, 0, idx, is_resident=False)
        slot = k & 1
        if self._slot_loaded_idx[slot] != idx:
            self._enqueue_prefetch(slot, idx)
        compute_stream.wait_event(self._dma_done[slot])
        nxt_k = (k + 1) % m
        nxt_slot = (k + 1) & 1
        if nxt_slot != slot:
            self._enqueue_prefetch(nxt_slot, self._stream_order[nxt_k])
        return _RingBlockCallable(self, slot, idx, is_resident=False)

    def __iter__(self) -> Iterator[_RingBlockCallable]:
        if not self._gpu_ready:
            self.ensure_gpu_ready()

        compute_stream = torch.cuda.current_stream(self._device)
        if not self._initialized_events:
            for ev in self._comp_done:
                ev.record(compute_stream)
            self._initialized_events = True

        self._step_count += 1
        m = len(self._stream_order)

        if m == 0:
            # 100% resident in VRAM — zero DMA overhead
            for i in range(self._n_layers):
                yield _RingBlockCallable(self, -1, i, is_resident=True)
            return

        if m == 1:
            # Only 1 non-resident block: load once into slot 0 and reuse
            only_idx = self._stream_order[0]
            if self._slot_loaded_idx[0] != only_idx:
                self._enqueue_prefetch(0, only_idx)
            for i in range(self._n_layers):
                if i in self._resident_indices:
                    yield _RingBlockCallable(self, -1, i, is_resident=True)
                else:
                    compute_stream.wait_event(self._dma_done[0])
                    yield _RingBlockCallable(self, 0, i, is_resident=False)
            return

        # General 2-slot ping-pong ring (works for BOTH even and odd M!)
        start_slot = self._start_slot
        first_idx = self._stream_order[0]
        if self._slot_loaded_idx[start_slot] != first_idx:
            self._enqueue_prefetch(start_slot, first_idx)

        stream_k = 0
        for i in range(self._n_layers):
            if i in self._resident_indices:
                # Resident block computes purely on GPU while DMA prefetches next streamed block!
                yield _RingBlockCallable(self, -1, i, is_resident=True)
                continue

            cur = (start_slot + stream_k) & 1
            nxt = (start_slot + stream_k + 1) & 1

            # Wait for current block DMA to finish before patching/computing
            compute_stream.wait_event(self._dma_done[cur])

            # Cross-step lookahead prefetch into the OTHER slot (`nxt != cur` always holds!)
            next_idx = self._stream_order[(stream_k + 1) % m]
            self._enqueue_prefetch(nxt, next_idx)

            yield _RingBlockCallable(self, cur, i, is_resident=False)
            stream_k += 1

        # Advance start slot so odd M seamlessly finds stream_order[0] already prefetched!
        self._start_slot = (start_slot + m) & 1

    def _exec_resident(self, idx: int, args: tuple, kwargs: dict) -> Any:
        compute_stream = torch.cuda.current_stream(self._device)
        if self._enable_timing:
            cs = torch.cuda.Event(enable_timing=True)
            ce = torch.cuda.Event(enable_timing=True)
            cs.record(compute_stream)
            out = self._resident_blocks[idx](*args, **kwargs)
            ce.record(compute_stream)
            self._comp_events.append((cs, ce))
            return out
        return self._resident_blocks[idx](*args, **kwargs)

    def _exec_streamed(self, slot: int, idx: int, args: tuple, kwargs: dict) -> Any:
        compute_stream = torch.cuda.current_stream(self._device)
        # Apply transient GPU-slot LoRA patches right before block forward (if any)
        if self._layer_patch_fns:
            self._apply_slot_patches(slot, idx)
        if self._enable_timing:
            cs = torch.cuda.Event(enable_timing=True)
            ce = torch.cuda.Event(enable_timing=True)
            cs.record(compute_stream)
            out = self._slot_templates[slot](*args, **kwargs)
            ce.record(compute_stream)
            self._comp_events.append((cs, ce))
        else:
            out = self._slot_templates[slot](*args, **kwargs)
        self._comp_done[slot].record(compute_stream)
        return out

    def get_stats(self, wall_sampling_s: float) -> dict[str, Any]:
        if not self._gpu_ready and not self._comp_events:
            return {
                "num_layers": self._n_layers,
                "resident_blocks": len(self._resident_indices),
                "streamed_blocks": len(self._stream_order),
                "steps_executed": self._step_count,
                "slab_mb": round(self.slab_bytes / (1024 ** 2), 2),
                "total_model_gb": round(self.total_gb, 2),
                "pack_s": round(self.pack_s, 2),
            }
        torch.cuda.synchronize(self._device)
        comp_ms = [s.elapsed_time(e) for s, e in self._comp_events]
        dma_ms = [s.elapsed_time(e) for s, e in self._dma_events]
        avg_comp = sum(comp_ms) / max(len(comp_ms), 1)
        avg_dma = sum(dma_ms) / max(len(dma_ms), 1)
        total_blocks = max(len(comp_ms), 1)
        ms_per_block_wall = (wall_sampling_s * 1000.0) / total_blocks
        exposed = max(0.0, ms_per_block_wall - avg_comp)
        hidden_pct = (
            100.0
            if not dma_ms
            else max(0.0, min(100.0, (1.0 - exposed / max(avg_dma, 1e-6)) * 100.0))
        )
        return {
            "num_layers": self._n_layers,
            "resident_blocks": len(self._resident_indices),
            "streamed_blocks": len(self._stream_order),
            "steps_executed": self._step_count,
            "total_block_calls": len(comp_ms),
            "slab_mb": round(self.slab_bytes / (1024 ** 2), 2),
            "total_model_gb": round(self.total_gb, 2),
            "ring_vram_mb": round(self.active_vram_bytes / (1024 ** 2), 1),
            "pack_s": round(self.pack_s, 2),
            "avg_dma_ms": round(avg_dma, 3),
            "avg_compute_ms": round(avg_comp, 3),
            "ms_per_block_wall": round(ms_per_block_wall, 3),
            "exposed_dma_ms": round(exposed, 3),
            "hidden_dma_pct": round(hidden_pct, 1),
        }
