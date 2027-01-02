"""Zero-stall 2-slot contiguous pinned ring-buffer streamer for PyTorch DiT models.

Pure PyTorch module (CUDA, or ROCm/HIP) with zero framework lock-in (ComfyUI
integration lives in `nodes.py`). Designed to stream full-precision (BF16/FP16) DiT weights whose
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

import dataclasses
import gc
import logging
import sys
import time
import weakref
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Optional

import torch
import torch.nn as nn

logger = logging.getLogger("ComfyUI-StrataRing")

_LIBC_MALLOC_TRIM: Optional[Callable[[int], int]] = None
try:
    import ctypes as _ctypes

    _libc = _ctypes.CDLL("libc.so.6")
    if hasattr(_libc, "malloc_trim"):
        _LIBC_MALLOC_TRIM = _libc.malloc_trim
except Exception:
    pass


# Windows keeps the pages of a memory-mapped checkpoint in the process working set after they are
# read, so packing would hold every block twice (file pages + pinned slab) until something trims it.
_WIN_KERNEL32: Any = None
if sys.platform == "win32":
    try:
        import ctypes as _ctypes

        class _MemoryBasicInformation(_ctypes.Structure):
            _fields_ = [
                ("BaseAddress", _ctypes.c_void_p),
                ("AllocationBase", _ctypes.c_void_p),
                ("AllocationProtect", _ctypes.c_ulong),
                ("PartitionId", _ctypes.c_ushort),
                ("RegionSize", _ctypes.c_size_t),
                ("State", _ctypes.c_ulong),
                ("Protect", _ctypes.c_ulong),
                ("Type", _ctypes.c_ulong),
            ]

        _WIN_KERNEL32 = _ctypes.WinDLL("kernel32")
        _WIN_KERNEL32.VirtualQuery.argtypes = [_ctypes.c_void_p, _ctypes.c_void_p, _ctypes.c_size_t]
        _WIN_KERNEL32.VirtualQuery.restype = _ctypes.c_size_t
        _WIN_KERNEL32.VirtualUnlock.argtypes = [_ctypes.c_void_p, _ctypes.c_size_t]
    except Exception:
        _WIN_KERNEL32 = None
_WIN_MEM_MAPPED = 0x40000


def _release_mapped_source_pages(src: torch.Tensor) -> None:
    """Drop a file-mapped CPU tensor's pages from the Windows working set once they are copied.

    `VirtualUnlock` on pages that are not locked removes them from the working set. The tensor
    stays valid: a later read brings the pages back from the file. Private memory is left alone,
    because trimming it could push it to the page file.
    """
    if _WIN_KERNEL32 is None or src.device.type != "cpu":
        return
    try:
        nbytes = src.numel() * src.element_size()
        if nbytes < _HOST_PAGE or not src.is_contiguous():
            return
        ptr = src.data_ptr()
        info = _MemoryBasicInformation()
        if not _WIN_KERNEL32.VirtualQuery(ptr, _ctypes.byref(info), _ctypes.sizeof(info)):
            return
        if info.Type == _WIN_MEM_MAPPED:
            _WIN_KERNEL32.VirtualUnlock(ptr, nbytes)
    except Exception:
        pass


def release_pinned_host_cache(run_gc: bool = True) -> None:
    """Return freed `pin_memory=True` slabs from PyTorch's CachingHostAllocator back to the OS.

    PyTorch caches `cudaHostAlloc` buffers by size bucket and never releases them on
    `del tensor` or `torch.cuda.empty_cache()`. Flushing `_host_emptyCache()` prevents
    40-128+ GB of unswappable pinned RAM from accumulating when switching models or
    clearing ComfyUI's model cache.
    """
    if run_gc:
        gc.collect()
    if torch.cuda.is_available():
        try:
            if hasattr(torch._C, "_host_emptyCache"):
                torch._C._host_emptyCache()
        except Exception:
            pass
    if _LIBC_MALLOC_TRIM is not None:
        try:
            _LIBC_MALLOC_TRIM(0)
        except Exception:
            pass


# How host slabs are page-locked (controlled by `pin_mode` parameter):
#   "register" (default): exact-size 4 KB page-aligned CPU allocation + `cudaHostRegister`.
#            Avoids PyTorch CachingHostAllocator's power-of-two rounding (e.g. 324 MB -> 512 MB,
#            680-828 MB -> 1 GiB), saving 30-50% pinned host RAM on 32-64 GB systems.
#   "torch": legacy `torch.empty(..., pin_memory=True)` via PyTorch's CachingHostAllocator.
_HOST_PAGE = 4096

# ROCm builds of PyTorch expose HIP through the `torch.cuda` namespace, including
# `torch.cuda.cudart().cudaHostRegister`, which is bound to `hipHostRegister`. The streaming code
# is therefore shared by both backends; these names only keep logs and telemetry accurate.
_IS_HIP: bool = getattr(torch.version, "hip", None) is not None
GPU_BACKEND: str = "ROCm/HIP" if _IS_HIP else "CUDA"
HOST_REGISTER_NAME: str = "hipHostRegister" if _IS_HIP else "cudaHostRegister"


def _drain_cuda_last_error() -> None:
    """Clear CUDA's per-thread last-error after a failed runtime call.

    A failed `cudaHostRegister` leaves the error in CUDA's per-thread error state, which
    the next PyTorch kernel-launch check would otherwise surface as an unrelated failure.
    ROCm's `cudart` binding has no `cudaGetLastError`, so HIP always takes the kernel-launch path.
    """
    try:
        cudart = torch.cuda.cudart()
        if hasattr(cudart, "cudaGetLastError"):
            cudart.cudaGetLastError()
            return
    except Exception:
        pass
    try:
        torch.zeros(1, device="cuda").add_(1)
        torch.cuda.synchronize()
    except Exception:
        pass


# HIP maps streams round-robin onto a few hardware queues (`GPU_MAX_HW_QUEUES`, default 4). A DMA
# stream that lands on the compute stream's queue is serialized with it, so transfers stop hiding
# behind compute (about 1 in 4 streams). Probe once per device, then keep the stream that passed.
_HIP_STREAM_CANDIDATES = 8
_HIP_DMA_STREAMS: dict[int, torch.cuda.Stream] = {}


def _stream_runs_beside_compute(stream: torch.cuda.Stream, device: torch.device) -> bool:
    """True if work on `stream` can finish while earlier compute-stream work is still running."""
    compute = torch.cuda.current_stream(device)
    a = torch.full((4096, 4096), 1e-3, dtype=torch.bfloat16, device=device)
    out = torch.empty_like(a)
    small = torch.empty(1024, device=device)
    torch.cuda.synchronize(device)
    for _ in range(8):
        torch.mm(a, a, out=out)
    busy = torch.cuda.Event()
    busy.record(compute)
    busy.query()  # HIP submits lazily; a query flushes the queue
    with torch.cuda.stream(stream):
        small.fill_(1.0)
        done = torch.cuda.Event()
        done.record(stream)
    deadline = time.perf_counter() + 2.0
    independent = False
    while time.perf_counter() < deadline:
        # Read `done` first: if compute is still busy afterwards, `done` really did overtake it.
        finished = done.query()
        if busy.query():
            break
        if finished:
            independent = True
            break
    torch.cuda.synchronize(device)
    return independent


def _get_dma_stream(device: torch.device) -> torch.cuda.Stream:
    """Return a stream for H2D prefetch; on HIP, one verified not to share the compute queue."""
    if not _IS_HIP:
        return torch.cuda.Stream(device=device)
    index = device.index if device.index is not None else torch.cuda.current_device()
    cached = _HIP_DMA_STREAMS.get(index)
    if cached is not None:
        return cached
    stream = torch.cuda.Stream(device=device)
    try:
        for attempt in range(_HIP_STREAM_CANDIDATES):
            if _stream_runs_beside_compute(stream, device):
                logger.debug("[StrataRing] HIP DMA stream verified independent (attempt %d)", attempt + 1)
                break
            stream = torch.cuda.Stream(device=device)
        else:
            logger.warning(
                "[StrataRing] No HIP stream ran alongside compute; transfers may add to step time. "
                "If GPU_MAX_HW_QUEUES is set to 1, raise it."
            )
    except RuntimeError as exc:  # e.g. not enough VRAM for the probe: output is unaffected
        logger.debug("[StrataRing] HIP stream probe skipped: %s", exc)
        return stream
    _HIP_DMA_STREAMS[index] = stream
    return stream


def _alloc_registered_host_slab(nbytes: int) -> Optional[tuple[torch.Tensor, torch.Tensor, int]]:
    """Allocate an exact-size, 4 KB page-aligned host slab and page-lock it with `cudaHostRegister`.

    Returns `(base, slab, ptr)` where `slab` is a 4 KB-aligned view into `base`, or `None`
    if registration fails (the CPU allocation is immediately discarded in that case).
    """
    base = torch.empty(nbytes + _HOST_PAGE, dtype=torch.uint8)
    off = (-base.data_ptr()) % _HOST_PAGE
    slab = base.narrow(0, off, nbytes)
    ptr = slab.data_ptr()
    try:
        rc = torch.cuda.cudart().cudaHostRegister(ptr, nbytes, 0)
        ok = int(rc) == 0
    except Exception:
        ok = False
    if not ok:
        _drain_cuda_last_error()
        return None
    return base, slab, ptr


def _unregister_host_slabs(ptrs: list[int], bases: list[torch.Tensor]) -> None:
    """Unpin `cudaHostRegister`'d slabs, THEN release the base tensors keeping their memory alive.

    Unregistering before freeing is mandatory: CUDA must release its page-lock before the
    CPU allocator can `munmap` or reuse the pages. Any views previously handed out (e.g. via
    `state_dict()`) remain valid as ordinary pageable RAM.
    """
    if ptrs:
        try:
            if torch.cuda.is_available() and torch.cuda.is_initialized():
                try:
                    torch.cuda.synchronize()
                except Exception:
                    pass
            cudart = torch.cuda.cudart()
            for p in ptrs:
                try:
                    cudart.cudaHostUnregister(p)
                except Exception:
                    pass
        except Exception:
            pass
    ptrs.clear()
    bases.clear()


@dataclass(frozen=True)
class _QuantParamField:
    field_name: str
    shape: torch.Size
    dtype: torch.dtype
    offset: int
    nbytes: int


@dataclass(frozen=True)
class _QuantMeta:
    """Zero-dependency descriptor for ComfyUI `QuantizedTensor` subclasses
    (int8_convrot, fp8_e4m3/e5m2, mxfp8, nvfp4, w4a8, w4a4_convrot)."""

    qt_cls: type
    layout_cls: str
    params_cls: type
    scalar_fields: tuple[tuple[str, Any], ...]
    tensor_fields: tuple[_QuantParamField, ...]

    @property
    def orig_dtype(self) -> torch.dtype:
        for k, v in self.scalar_fields:
            if k == "orig_dtype" and isinstance(v, torch.dtype):
                return v
        return torch.bfloat16


@dataclass(frozen=True)
class _SlabEntry:
    name: str
    shape: torch.Size
    dtype: torch.dtype
    offset: int
    nbytes: int
    is_param: bool
    quant: Optional[_QuantMeta] = None


def _is_quantized_tensor(t: Any) -> bool:
    return (
        type(t) is not torch.Tensor
        and isinstance(t, torch.Tensor)
        and hasattr(t, "_qdata")
        and hasattr(t, "_layout_cls")
        and hasattr(t, "_params")
        and type(t._qdata) is torch.Tensor
        and isinstance(t._layout_cls, str)
        and dataclasses.is_dataclass(t._params)
    )


def _materialize_entry_view(slab: torch.Tensor, e: _SlabEntry) -> torch.Tensor:
    qdata = slab[e.offset : e.offset + e.nbytes].view(e.dtype).view(e.shape)
    if e.quant is None:
        return qdata
    q = e.quant
    p_kwargs = dict(q.scalar_fields)
    for tf in q.tensor_fields:
        p_kwargs[tf.field_name] = slab[tf.offset : tf.offset + tf.nbytes].view(tf.dtype).view(tf.shape)
    return q.qt_cls(qdata, q.layout_cls, q.params_cls(**p_kwargs))


def _pack_entry_into_slab(slab: torch.Tensor, raw: torch.Tensor, e: _SlabEntry) -> None:
    if e.quant is None:
        slab[e.offset : e.offset + e.nbytes].view(e.dtype).view(e.shape).copy_(raw.detach().cpu())
        _release_mapped_source_pages(raw)
        return
    slab[e.offset : e.offset + e.nbytes].view(e.dtype).view(e.shape).copy_(raw._qdata.detach().cpu())
    _release_mapped_source_pages(raw._qdata)
    for tf in e.quant.tensor_fields:
        src_t = getattr(raw._params, tf.field_name)
        slab[tf.offset : tf.offset + tf.nbytes].view(tf.dtype).view(tf.shape).copy_(src_t.detach().cpu())


def _get_parent_and_leaf(module: nn.Module, qualname: str) -> tuple[nn.Module, str]:
    parts = qualname.split(".")
    parent = module
    for p in parts[:-1]:
        parent = getattr(parent, p)
    return parent, parts[-1]


def _set_nested_tensor(
    module: nn.Module,
    qualname: str,
    new_tensor: torch.Tensor,
    is_param: bool,
) -> None:
    parent, leaf = _get_parent_and_leaf(module, qualname)
    if is_param:
        old = getattr(parent, leaf)
        if isinstance(old, nn.Parameter) and type(old.data) is torch.Tensor and type(new_tensor) is torch.Tensor:
            if old.requires_grad:
                old.requires_grad_(False)
            old.data = new_tensor
        else:
            p = nn.Parameter(new_tensor, requires_grad=False)
            if _is_quantized_tensor(new_tensor):
                # `nn.Parameter(QuantizedTensor)` calls `aten.detach`, which in `comfy_kitchen`
                # clones `_params` (scale, block_scale, s_channel, codebook) into standalone
                # tensors detached from the GPU ring slab! Rebind `_qdata` and `_params`
                # zero-copy onto the live slab views so every DMA updates scales too.
                object.__setattr__(p, "_qdata", new_tensor._qdata)
                object.__setattr__(p, "_params", new_tensor._params)
            setattr(parent, leaf, p)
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


def _build_entry(name: str, raw: torch.Tensor, is_param: bool, offset: int) -> Optional[tuple[_SlabEntry, int]]:
    if type(raw) is torch.Tensor:
        offset = (offset + 255) & ~255
        nbytes = raw.numel() * raw.element_size()
        return _SlabEntry(name, raw.shape, raw.dtype, offset, nbytes, is_param, quant=None), offset + nbytes

    if _is_quantized_tensor(raw):
        qdata = raw._qdata
        offset = (offset + 255) & ~255
        q_nbytes = qdata.numel() * qdata.element_size()
        q_off = offset
        offset += q_nbytes

        scalar_fields: list[tuple[str, Any]] = []
        tensor_fields: list[_QuantParamField] = []
        params = raw._params
        for f in dataclasses.fields(params):
            val = getattr(params, f.name)
            if isinstance(val, torch.Tensor):
                if type(val) is not torch.Tensor:
                    return None
                offset = (offset + 255) & ~255
                f_nbytes = val.numel() * val.element_size()
                tensor_fields.append(_QuantParamField(f.name, val.shape, val.dtype, offset, f_nbytes))
                offset += f_nbytes
            else:
                scalar_fields.append((f.name, val))

        qmeta = _QuantMeta(
            qt_cls=type(raw),
            layout_cls=raw._layout_cls,
            params_cls=type(params),
            scalar_fields=tuple(scalar_fields),
            tensor_fields=tuple(tensor_fields),
        )
        return _SlabEntry(name, qdata.shape, qdata.dtype, q_off, q_nbytes, is_param, quant=qmeta), offset

    return None


def _matches_entry(raw: torch.Tensor, e: _SlabEntry) -> bool:
    if e.quant is None:
        return type(raw) is torch.Tensor and raw.shape == e.shape and raw.dtype == e.dtype
    if not _is_quantized_tensor(raw):
        return False
    q = e.quant
    if type(raw) is not q.qt_cls or raw._layout_cls != q.layout_cls or type(raw._params) is not q.params_cls:
        return False
    if raw._qdata.shape != e.shape or raw._qdata.dtype != e.dtype:
        return False
    params = raw._params
    for k, expected_v in q.scalar_fields:
        if getattr(params, k, None) != expected_v:
            return False
    for tf in q.tensor_fields:
        v = getattr(params, tf.field_name, None)
        if type(v) is not torch.Tensor or v.shape != tf.shape or v.dtype != tf.dtype:
            return False
    return True


def inspect_homogeneous_module_list(
    blocks: nn.ModuleList,
    min_blocks: int = 4,
    min_total_bytes: int = 128 * 1024 * 1024,
) -> Optional[tuple[list[_SlabEntry], int, int]]:
    """Inspect whether `blocks` is a homogeneous DiT ModuleList suitable for slab streaming.

    Returns `(entries, slab_bytes, total_bytes)` if compatible, else `None`.
    Supports BOTH plain `torch.Tensor` weights (BF16/FP16/FP32) AND ComfyUI
    `QuantizedTensor` weights (int8_convrot, fp8, mxfp8, nvfp4, w4a8, w4a4_convrot)
    whose underlying `_qdata` and scale/metadata tensors match across blocks `0..N-1`.
    """
    n = len(blocks)
    if n < min_blocks:
        return None

    entries: list[_SlabEntry] = []
    offset = 0
    for name, p in blocks[0].named_parameters():
        built = _build_entry(name, p.data, True, offset)
        if built is None:
            return None
        entry, offset = built
        entries.append(entry)
    for name, b in blocks[0].named_buffers():
        if b is None:
            continue
        built = _build_entry(name, b, False, offset)
        if built is None:
            return None
        entry, offset = built
        entries.append(entry)

    if not entries:
        return None

    # Pad total slab size to OS 4 KB page boundary for clean page-locked DMA transfers
    slab_bytes = (offset + 4095) & ~4095
    total_bytes = slab_bytes * n
    if total_bytes < min_total_bytes:
        return None

    # Verify structural homogeneity across all N blocks
    expected_n_params = sum(1 for e in entries if e.is_param)
    for i in range(1, n):
        blk = blocks[i]
        p_map = dict(blk.named_parameters())
        b_map = dict(blk.named_buffers())
        if len(p_map) != expected_n_params:
            return None
        for e in entries:
            src = p_map.get(e.name) if e.is_param else b_map.get(e.name)
            if src is None:
                return None
            raw = src.data if e.is_param else src
            if not _matches_entry(raw, e):
                return None

    return entries, slab_bytes, total_bytes


class _RingSubmoduleProxy:
    """Live-resolving submodule proxy returned by `_RingBlockCallable.__getattr__` when
    external block-replace hooks (such as `ComfyUI-MiniMaxH3-Accelerator`'s `RefKVCache`)
    read `block.attn` *before* calling `block(...)`.

    Every call and attribute lookup dispatches to `ring._active_blk` while `_exec_block(idx)`
    is running, so odd ping-pong slots and hybrid resident/streamed splits always use block
    `idx`'s real GPU weights instead of aliasing `slot_templates[0]`.
    """

    __slots__ = ("_ring_ref", "_idx", "_path")

    def __init__(self, ring: "StrataRingModuleList", idx: int, path: tuple[str, ...]):
        self._ring_ref = weakref.ref(ring)
        self._idx = idx
        self._path = path

    def _resolve_block(self) -> tuple["StrataRingModuleList", int, nn.Module, bool]:
        ring = object.__getattribute__(self, "_ring_ref")()
        if ring is None:
            raise RuntimeError("[StrataRing] Attempted to access block submodule after StrataRingModuleList was released.")
        idx = object.__getattribute__(self, "_idx")
        if ring._active_idx == idx and ring._active_blk is not None:
            return ring, idx, ring._active_blk, True
        res_blk = ring._resident_blocks.get(idx)
        if res_blk is not None:
            return ring, idx, res_blk, True
        return ring, idx, ring._slot_templates[0], False

    def _resolve(self) -> Any:
        _, _, obj, _ = self._resolve_block()
        for attr in object.__getattribute__(self, "_path"):
            obj = getattr(obj, attr)
        return obj

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._resolve()(*args, **kwargs)

    def __getattr__(self, sub_name: str) -> Any:
        ring, idx, obj, is_live = self._resolve_block()
        path = object.__getattribute__(self, "_path")
        for attr in path:
            obj = getattr(obj, attr)
        val = getattr(obj, sub_name)
        if not is_live and isinstance(val, nn.Module):
            return _RingSubmoduleProxy(ring, idx, (*path, sub_name))
        return val


class _RingBlockCallable:
    """Lazy proxy yielded by `StrataRingModuleList.__iter__` / `__getitem__`.

    Deferring DMA scheduling until `__call__` guarantees that inspection patterns
    such as `list(self.blocks)` (used by ComfyUI's `make_prefetch_queue` in MiniMax H3
    and LTX-2) or slicing `self.blocks[:k]` trigger ZERO premature transfers or step
    increments. Exposes empty `.modules()` / `.parameters()` iterators so host prefetch
    walkers safely treat StrataRing-managed blocks as a no-op.
    """

    __slots__ = ("_ring_ref", "_idx")

    def __init__(self, ring: "StrataRingModuleList", idx: int):
        # Weak reference breaks the `ring._proxies <-> _RingBlockCallable` cycle so
        # evicted models release their pinned host slabs immediately when dropped.
        self._ring_ref = weakref.ref(ring)
        self._idx = idx

    def _get_ring(self) -> "StrataRingModuleList":
        ring = object.__getattribute__(self, "_ring_ref")()
        if ring is None:
            raise RuntimeError("[StrataRing] Attempted to call block proxy after StrataRingModuleList was released.")
        return ring

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._get_ring()._exec_block(object.__getattribute__(self, "_idx"), args, kwargs)

    def modules(self) -> Iterator[nn.Module]:
        return iter(())

    def parameters(self, recurse: bool = True) -> Iterator[nn.Parameter]:
        return iter(())

    def named_parameters(self, prefix: str = "", recurse: bool = True) -> Iterator[tuple[str, nn.Parameter]]:
        return iter(())

    def __getattr__(self, name: str) -> Any:
        ring = self._get_ring()
        idx = object.__getattribute__(self, "_idx")
        # During active block execution (e.g. ComfyUI Model Sparse Attention / VSA calling
        # `block.attn`), always resolve directly to the live GPU slot (slot 0, slot 1, or resident)!
        if ring._active_idx == idx and ring._active_blk is not None:
            return getattr(ring._active_blk, name)
        res_blk = ring._resident_blocks.get(idx)
        if res_blk is not None:
            return getattr(res_blk, name)
        val = getattr(ring._slot_templates[0], name)
        # If an external block-replace hook (e.g. MiniMaxH3Accelerator RefKVCache) reads a
        # child nn.Module like `block.attn` *before* entering `block(...)`, return a live-resolving
        # proxy so subsequent calls inside `block.forward()` dispatch to the active ping-pong slot
        # rather than pinning slot 0 (which is concurrently overwritten by lookahead DMA on odd blocks).
        if isinstance(val, nn.Module):
            return _RingSubmoduleProxy(ring, idx, (name,))
        return val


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
        pin_mode: str = "register",
    ):
        super().__init__()
        spec = inspect_homogeneous_module_list(orig_blocks, min_blocks=2, min_total_bytes=0)
        if spec is None:
            raise TypeError("orig_blocks is not a homogeneous ModuleList")
        entries, slab_bytes, total_bytes = spec

        self._n_layers: int = len(orig_blocks)
        self._device: torch.device = torch.device(device)
        self._enable_timing: bool = enable_timing
        self._entries: list[_SlabEntry] = entries
        self._entry_by_name: dict[str, _SlabEntry] = {e.name: e for e in entries}
        self.slab_bytes: int = slab_bytes
        self.total_bytes: int = total_bytes
        self.total_gb: float = total_bytes / 1e9
        self.has_quantized_weights: bool = any(e.quant is not None for e in entries)

        # 1. Pack all N blocks into immutable 256-byte-aligned pinned host slabs,
        #    releasing each original unpinned block IMMEDIATELY after copying so
        #    peak host RAM stays ~1.0x model size instead of spiking to 2.0x!
        import copy as _copy
        import ctypes as _ctypes

        _libc_trim = None
        try:
            _libc = _ctypes.CDLL("libc.so.6")
            if hasattr(_libc, "malloc_trim"):
                _libc_trim = _libc.malloc_trim
        except Exception:
            pass

        t0 = time.perf_counter()
        pin_mode = (pin_mode or "register").strip().lower()
        pin_host = True
        use_register = (pin_mode == "register") and torch.cuda.is_available()
        self._host_slabs: list[torch.Tensor] = []
        self._slot_templates: list[nn.Module] = []
        # `cudaHostRegister` bookkeeping: registered pointers + owning base tensors.
        # Finalizer guarantees unregister-before-free on both `release_all()` and GC.
        self._reg_ptrs: list[int] = []
        self._reg_bases: list[torch.Tensor] = []
        self._pin_finalizer = weakref.finalize(self, _unregister_host_slabs, self._reg_ptrs, self._reg_bases)
        self._pin_finalizer.atexit = False  # OS unpins automatically on process exit
        for i in range(self._n_layers):
            blk = orig_blocks[i]
            p_map = dict(blk.named_parameters())
            b_map = dict(blk.named_buffers())
            slab = None
            if pin_host and use_register:
                got = _alloc_registered_host_slab(self.slab_bytes)
                if got is not None:
                    base, slab, ptr = got
                    self._reg_bases.append(base)
                    self._reg_ptrs.append(ptr)
                    del base
                else:
                    use_register = False
                    logger.warning(
                        "[StrataRing] %s failed at block %d/%d; falling back to "
                        "torch pin_memory (rounded up to a power of two) for the remaining blocks",
                        HOST_REGISTER_NAME, i, self._n_layers,
                    )
            if pin_host and slab is None:
                try:
                    slab = torch.empty(self.slab_bytes, dtype=torch.uint8, pin_memory=True)
                except RuntimeError as exc:
                    # Earlier blocks are already packed and their original weights freed, so
                    # raising here would leave the model gutted. Keep going in pageable RAM:
                    # slower H2D copies that no longer overlap compute, but correct output.
                    pin_host = False
                    logger.warning(
                        "[StrataRing] Pinned host allocation failed at block %d/%d (%s); "
                        "packing the remaining blocks into pageable RAM, transfers will not overlap compute",
                        i, self._n_layers, exc,
                    )
            if slab is None:
                slab = torch.empty(self.slab_bytes, dtype=torch.uint8)
            for e in self._entries:
                src = p_map[e.name].data if e.is_param else b_map[e.name]
                _pack_entry_into_slab(slab, src, e)
                del src
                # Free original CPU weight immediately to keep host RAM strictly ~1x
                parent, leaf = _get_parent_and_leaf(blk, e.name)
                empty = torch.empty(0, dtype=e.dtype)
                if e.is_param:
                    setattr(parent, leaf, nn.Parameter(empty, requires_grad=False))
                else:
                    parent._buffers[leaf] = empty
            self._host_slabs.append(slab)
            if i < 2:
                self._slot_templates.append(blk)
            else:
                orig_blocks[i] = nn.Identity()
            p_map.clear()
            b_map.clear()
            if self.slab_bytes >= 64 * 1024 * 1024 or (i & 3) == 3:
                gc.collect()
                if _libc_trim is not None:
                    _libc_trim(0)
        self.pack_s: float = time.perf_counter() - t0
        # Note: PyTorch 2.13's `Tensor.is_pinned()` only checks its own CachingHostAllocator
        # metadata and returns False for `cudaHostRegister`'d buffers even though CUDA reports
        # `cudaMemoryTypeHost` and runs full hardware async DMA. Treat successfully registered
        # pointers as pinned DMA alongside `Tensor.is_pinned()`.
        reg_ptr_set = set(self._reg_ptrs)
        self.is_pinned_dma: bool = bool(self._host_slabs) and all(
            (s.data_ptr() in reg_ptr_set) or s.is_pinned() for s in self._host_slabs
        )
        self.is_page_aligned: bool = bool(self._host_slabs and (self._host_slabs[0].data_ptr() % 4096 == 0))
        n_reg = len(self._reg_ptrs)
        if not self.is_pinned_dma:
            self.pin_method: str = "pageable" if n_reg == 0 else f"mixed: {n_reg} registered, rest pageable"
        elif n_reg == self._n_layers:
            self.pin_method = HOST_REGISTER_NAME
        elif n_reg == 0:
            self.pin_method = "pin_memory"
        else:
            self.pin_method = f"mixed: {n_reg} {HOST_REGISTER_NAME} / {self._n_layers - n_reg} pin_memory"
        if _libc_trim is not None:
            _libc_trim(0)

        # 2. Strip any ComfyUI DynamicVRAM (comfy-aimdo) C-pointer handles (_v, _pin_state,
        #    _pins, _prefetch, _comfy_graph, etc.) from template shells BEFORE deepcopy so
        #    ModelVBAR/HostBuffer C pointers are NEVER duplicated and double-freed in tcache!
        #    Also enable `comfy_cast_weights = True` so mixed-precision layers (e.g. FP32 t_emb
        #    into BF16/FP16 adaln_proj under DynamicVRAM) auto-cast cleanly.
        _AIMDO_TRANSIENT_ATTRS = (
            "_v",
            "_v_block",
            "_v_block_faulted",
            "_pin_state",
            "_pins",
            "_prefetch",
            "_comfy_graph",
            "weight_lowvram_function",
            "bias_lowvram_function",
        )
        # Weights a previous stock run left resident in VRAM. Their storage may already be freed, and
        # deepcopy would crash on it. `None` is ComfyUI's own "not resident" value for these.
        _AIMDO_RESIDENT_ATTRS = ("_v_weight", "_v_bias", "_v_signature")
        for tmpl in self._slot_templates:
            for sub in tmpl.modules():
                for a in _AIMDO_RESIDENT_ATTRS:
                    if a in sub.__dict__:
                        setattr(sub, a, None)
                group = sub.__dict__.get("_combined_linear")
                if group is not None:
                    for a in ("_v", "_v_weight"):
                        if hasattr(group, a):
                            setattr(group, a, None)
                for a in _AIMDO_TRANSIENT_ATTRS:
                    if hasattr(sub, a):
                        try:
                            delattr(sub, a)
                        except Exception:
                            pass
                if hasattr(sub, "comfy_cast_weights"):
                    sub.comfy_cast_weights = True

        # Keep a clean 0-byte blueprint shell OUTSIDE PyTorch's `_modules` registry (via
        # `object.__setattr__`) so host frameworks like ComfyUI DynamicVRAM/aimdo NEVER walk
        # into it or attach `_v` / `_pin_state` HostBuffer C pointers that deepcopy would duplicate!
        object.__setattr__(self, "_blueprint_shell", _copy.deepcopy(self._slot_templates[0]))

        # Detach empty original shells from orig_blocks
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
        # Plain tensors mutate transient GPU slab view in-place; QuantizedTensor entries
        # attach transiently via ComfyUI's `weight_function` / `bias_function` hooks.
        self._active_patch_fingerprint: Any = None
        self._layer_patch_fns: dict[int, list[tuple[_SlabEntry, Callable[[torch.Tensor], None]]]] = {}
        self._quant_layer_patch_fns: dict[int, list[tuple[_SlabEntry, Callable[[torch.Tensor], torch.Tensor]]]] = {}
        self._warned_no_cast_hook: bool = False
        self._resident_patched_fingerprint: Any = None

        # Runtime execution / interrupt / telemetry state
        self._active_idx: int = -1
        self._active_blk: Optional[nn.Module] = None
        self._check_interrupt: Optional[Callable[[], None]] = None
        self._step_count: int = 0
        self._comp_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        self._dma_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []

        # Stable per-block lazy proxies (zero DMA on list(self.blocks) / indexing)
        self._proxies: list[_RingBlockCallable] = [
            _RingBlockCallable(self, i) for i in range(self._n_layers)
        ]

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
                destination[p_idx + e.name] = _materialize_entry_view(slab, e)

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

        # Deep-copy 0-byte blueprint shell (zero GPU memory allocation), then bind slab views
        shell = copy.deepcopy(self._blueprint_shell)
        for e in self._entries:
            view = _materialize_entry_view(slab, e)
            _set_nested_tensor(shell, e.name, view, is_param=e.is_param)
        return shell

    def _bind_template(self, slot: int, slab: torch.Tensor) -> None:
        blk = self._slot_templates[slot]
        for e in self._entries:
            view = _materialize_entry_view(slab, e)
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

        self._dma_stream = _get_dma_stream(self._device)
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
        self._active_idx = -1
        self._active_blk = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def reset_stream_state(self) -> None:
        """Cleanly synchronize and reset ring event/slot state (safe recovery after mid-step interrupt)."""
        self._active_idx = -1
        self._active_blk = None
        if not self._gpu_ready:
            return
        try:
            torch.cuda.synchronize(self._device)
        except Exception:
            pass
        self._slot_loaded_idx = [-1] * max(len(self._dev_slabs), 1)
        self._slot_patched = [False] * max(len(self._dev_slabs), 1)
        self._start_slot = 0
        self._initialized_events = False

    def release_all(self) -> None:
        """Free both GPU VRAM slabs and pinned host slabs, returning pinned RAM to the OS."""
        self.release_gpu()
        self._host_slabs = []
        self._pin_finalizer()  # unregister cudaHostRegister'ed slabs before freeing backing tensors
        self._layer_patch_fns.clear()
        self._quant_layer_patch_fns.clear()
        self._active_patch_fingerprint = None
        release_pinned_host_cache(run_gc=True)

    def __del__(self) -> None:
        try:
            self._dev_slabs = []
            self._resident_slabs.clear()
            self._resident_blocks.clear()
            self._host_slabs = []
            self._layer_patch_fns.clear()
            self._quant_layer_patch_fns.clear()
        except Exception:
            pass
        try:
            release_pinned_host_cache(run_gc=False)
        except Exception:
            pass

    def _supports_cast_hook(self, name: str) -> bool:
        """True if the parameter's module is a ComfyUI cast op with weight/bias_function lists."""
        if not self._slot_templates:
            return False
        try:
            parent, leaf = _get_parent_and_leaf(self._slot_templates[0], name)
        except AttributeError:
            return False
        if leaf == "weight":
            attr = "weight_function"
        elif leaf == "bias":
            attr = "bias_function"
        else:
            return False
        return isinstance(getattr(parent, attr, None), list) and hasattr(parent, "comfy_cast_weights")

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
        resolved_quant: dict[int, list[tuple[_SlabEntry, Callable[[torch.Tensor], torch.Tensor]]]] = {}
        n_runtime = 0
        for idx, items in layer_patch_fns.items():
            resolved_items: list[tuple[_SlabEntry, Callable[[torch.Tensor], None]]] = []
            resolved_q_items: list[tuple[_SlabEntry, Callable[[torch.Tensor], torch.Tensor]]] = []
            for param_name, fn in items:
                entry = self._entry_by_name.get(param_name)
                if entry is None:
                    continue
                runtime_fn = getattr(fn, "_strata_runtime", None)
                if runtime_fn is not None and entry.quant is None:
                    # Plain FP8: apply at cast time if the layer exposes ComfyUI's weight/bias_function hook.
                    if self._supports_cast_hook(entry.name):
                        resolved_q_items.append((entry, runtime_fn))
                        n_runtime += 1
                        continue
                    if not self._warned_no_cast_hook:
                        self._warned_no_cast_hook = True
                        logger.warning(
                            "[StrataRing] Layer %s has no ComfyUI weight_function hook; baking LoRA into FP8 "
                            "with stochastic rounding instead (may add grain).",
                            entry.name,
                        )
                    resolved_items.append((entry, fn))
                    continue
                if entry.quant is not None:
                    def _make_qwrap(inner_fn: Callable[[torch.Tensor], None]) -> Callable[[torch.Tensor], torch.Tensor]:
                        def _wrap(w: torch.Tensor) -> torch.Tensor:
                            inner_fn(w)
                            return w
                        return _wrap

                    resolved_q_items.append((entry, _make_qwrap(fn)))
                else:
                    resolved_items.append((entry, fn))
            if resolved_items:
                resolved[idx] = resolved_items
            if resolved_q_items:
                resolved_quant[idx] = resolved_q_items

        self._layer_patch_fns = resolved
        self._quant_layer_patch_fns = resolved_quant
        if n_runtime and fingerprint != self._active_patch_fingerprint:
            logger.info(
                "[StrataRing] Plain FP8 + LoRA: %d weights patched at runtime in compute dtype "
                "(FP8 base untouched, no re-rounding)",
                n_runtime,
            )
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

    def __getitem__(self, idx: int | slice) -> _RingBlockCallable | list[_RingBlockCallable]:
        """Return lazy block proxy (or slice of proxies) with zero premature DMA."""
        return self._proxies[idx]

    def __getattr__(self, name: str) -> Any:
        """Allow `getattr(ring, '0')` (e.g. ComfyUI `comfy.utils.get_attr`) without exposing blocks to `modules()`."""
        try:
            return super().__getattr__(name)
        except AttributeError:
            if name.isdigit():
                idx = int(name)
                if 0 <= idx < self._n_layers:
                    return self._proxies[idx]
            raise

    def __iter__(self) -> Iterator[_RingBlockCallable]:
        """Yield lazy block proxies with zero premature DMA (safe for `list(self.blocks)`)."""
        return iter(self._proxies)

    def _exec_block(self, idx: int, args: tuple, kwargs: dict) -> Any:
        """Schedule async lookahead DMA and execute block `idx` on GPU."""
        if self._check_interrupt is not None:
            self._check_interrupt()

        if not self._gpu_ready:
            self.ensure_gpu_ready()

        compute_stream = torch.cuda.current_stream(self._device)
        if not self._initialized_events:
            for ev in self._comp_done:
                ev.record(compute_stream)
            self._initialized_events = True

        if idx == 0:
            self._step_count += 1

        m = len(self._stream_order)

        if idx in self._resident_indices:
            # Opportunistically prime the first streamed block while resident block 0 computes
            if idx == 0 and m > 0:
                first_idx = self._stream_order[0]
                slot0 = 0 if m == 1 else self._start_slot
                if self._slot_loaded_idx[slot0] != first_idx:
                    self._enqueue_prefetch(slot0, first_idx)
            return self._exec_resident(idx, args, kwargs)

        k = self._stream_pos[idx]

        if m == 1:
            if self._slot_loaded_idx[0] != idx:
                self._enqueue_prefetch(0, idx)
            compute_stream.wait_event(self._dma_done[0])
            return self._exec_streamed(0, idx, args, kwargs)

        # General 2-slot ping-pong ring (supports BOTH even and odd M!)
        cur = (self._start_slot + k) & 1
        nxt = (cur + 1) & 1

        # Host backpressure on slot `cur`'s PREVIOUS compute (2 blocks ago):
        # Adds 0 ms GPU stall (block k-1 is still executing on GPU) while preventing Python
        # from queueing 50 blocks ahead so ComfyUI's Cancel/Interrupt responds within ~1 block!
        self._comp_done[cur].synchronize()
        if self._check_interrupt is not None:
            self._check_interrupt()

        if self._slot_loaded_idx[cur] != idx:
            self._enqueue_prefetch(cur, idx)

        # Wait for current block DMA to finish before patching/computing
        compute_stream.wait_event(self._dma_done[cur])

        # Cross-step lookahead prefetch into the OTHER slot (`nxt != cur` always holds!)
        next_idx = self._stream_order[(k + 1) % m]
        self._enqueue_prefetch(nxt, next_idx)

        out = self._exec_streamed(cur, idx, args, kwargs)

        # Advance start slot after last streamed block so odd M finds stream_order[0] already prefetched!
        if k == m - 1:
            self._start_slot = (self._start_slot + m) & 1

        return out

    def _call_block_with_quant_patches(self, blk: nn.Module, idx: int, args: tuple, kwargs: dict) -> Any:
        q_patches = self._quant_layer_patch_fns.get(idx)
        if not q_patches:
            return blk(*args, **kwargs)
        restores: list[tuple[nn.Module, str, list]] = []
        try:
            for entry, wf in q_patches:
                parent, leaf = _get_parent_and_leaf(blk, entry.name)
                attr = "bias_function" if leaf == "bias" else "weight_function"
                if hasattr(parent, attr):
                    prev = getattr(parent, attr)
                    restores.append((parent, attr, prev))
                    setattr(parent, attr, [*prev, wf])
            return blk(*args, **kwargs)
        finally:
            for parent, attr, prev in reversed(restores):
                setattr(parent, attr, prev)

    def _exec_resident(self, idx: int, args: tuple, kwargs: dict) -> Any:
        compute_stream = torch.cuda.current_stream(self._device)
        blk = self._resident_blocks[idx]
        self._active_idx = idx
        self._active_blk = blk
        try:
            if self._enable_timing:
                cs = torch.cuda.Event(enable_timing=True)
                ce = torch.cuda.Event(enable_timing=True)
                cs.record(compute_stream)
                out = self._call_block_with_quant_patches(blk, idx, args, kwargs)
                ce.record(compute_stream)
                self._comp_events.append((cs, ce))
                return out
            return self._call_block_with_quant_patches(blk, idx, args, kwargs)
        finally:
            self._active_idx = -1
            self._active_blk = None

    def _exec_streamed(self, slot: int, idx: int, args: tuple, kwargs: dict) -> Any:
        compute_stream = torch.cuda.current_stream(self._device)
        blk = self._slot_templates[slot]
        self._active_idx = idx
        self._active_blk = blk
        try:
            if self._enable_timing:
                cs = torch.cuda.Event(enable_timing=True)
                ce = torch.cuda.Event(enable_timing=True)
                cs.record(compute_stream)
                if self._layer_patch_fns:
                    self._apply_slot_patches(slot, idx)
                out = self._call_block_with_quant_patches(blk, idx, args, kwargs)
                ce.record(compute_stream)
                self._comp_events.append((cs, ce))
            else:
                if self._layer_patch_fns:
                    self._apply_slot_patches(slot, idx)
                out = self._call_block_with_quant_patches(blk, idx, args, kwargs)
            return out
        finally:
            self._active_idx = -1
            self._active_blk = None
            self._comp_done[slot].record(compute_stream)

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
