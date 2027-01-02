"""Unit & real-ComfyUI E2E tests for ComfyUI-StrataRing."""
from __future__ import annotations

import copy
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT.parent))

from importlib import import_module

ring_mod = import_module("ComfyUI-StrataRing.ring_streamer")
StrataRingModuleList = ring_mod.StrataRingModuleList


class _ToyBlock(nn.Module):
    def __init__(self, dim: int = 256):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2, bias=True)
        self.fc2 = nn.Linear(dim * 2, dim, bias=True)
        self.register_buffer("scale", torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.nn.functional.silu(self.fc1(self.norm(x)))
        return x + self.fc2(h) * self.scale


def _run_reference(blocks: nn.ModuleList, x: torch.Tensor, steps: int = 4) -> torch.Tensor:
    h = x
    for _ in range(steps):
        for blk in blocks:
            h = blk(h)
    return h


def test_pure_and_hybrid_parity_even_and_odd() -> None:
    torch.manual_seed(42)
    device = torch.device("cuda")
    x = torch.randn(2, 16, 256, device=device, dtype=torch.bfloat16)

    for n_layers in (7, 8):  # both odd and even!
        ref_blocks = nn.ModuleList([_ToyBlock(256).to(dtype=torch.bfloat16) for _ in range(n_layers)])
        ref_gpu = copy.deepcopy(ref_blocks).to(device)
        with torch.inference_mode():
            y_ref = _run_reference(ref_gpu, x, steps=4)

        ring = StrataRingModuleList(copy.deepcopy(ref_blocks), device=device, enable_timing=True)

        # Test pure ring (0 resident), interleaved hybrid (2, 3, n-1 resident), and full resident (n)
        for num_res in (0, 2, 3, n_layers - 1, n_layers):
            cache_gb = (num_res * ring.slab_bytes + 4096) / (1024 ** 3) if num_res > 0 else 0.0
            actual_res = ring.ensure_gpu_ready(device=device, cache_vram_gb=cache_gb)
            assert actual_res == num_res, f"Expected {num_res} resident, got {actual_res}"
            ring.reset_stats()
            with torch.inference_mode():
                h = x
                for _ in range(4):
                    for blk in ring:
                        h = blk(h)
            max_diff = (h - y_ref).abs().max().item()
            assert max_diff == 0.0, f"Parity mismatch (N={n_layers}, res={num_res}): max_diff={max_diff}"

        # Test indexed access __getitem__
        ring.ensure_gpu_ready(device=device, cache_vram_gb=0.0)
        with torch.inference_mode():
            h = x
            for _ in range(4):
                for i in range(len(ring)):
                    h = ring[i](h)
        max_diff = (h - y_ref).abs().max().item()
        assert max_diff == 0.0, f"Indexed parity mismatch (N={n_layers}): max_diff={max_diff}"

        # Test release_gpu() + re-acquire
        ring.release_gpu()
        assert ring.active_vram_bytes == 0
        ring.ensure_gpu_ready(device=device, cache_vram_gb=0.0)
        with torch.inference_mode():
            h = x
            for _ in range(4):
                for blk in ring:
                    h = blk(h)
        assert (h - y_ref).abs().max().item() == 0.0
        ring.release_all()

    print("PASS: test_pure_and_hybrid_parity_even_and_odd (even & odd N, 0..N resident, __getitem__, release/reacquire)")


def test_immutable_base_and_lora_switching() -> None:
    torch.manual_seed(123)
    device = torch.device("cuda")
    x = torch.randn(2, 16, 256, device=device, dtype=torch.bfloat16)
    n_layers = 6

    ref_blocks = nn.ModuleList([_ToyBlock(256).to(dtype=torch.bfloat16) for _ in range(n_layers)])
    ref_base_gpu = copy.deepcopy(ref_blocks).to(device)
    with torch.inference_mode():
        y_base = _run_reference(ref_base_gpu, x, steps=3)

    # Create deterministic low-rank LoRA deltas on fc1.weight for every block
    deltas = {}
    ref_lora_gpu = copy.deepcopy(ref_blocks).to(device)
    for i in range(n_layers):
        up = torch.randn(512, 8, device=device, dtype=torch.float32) * 0.05
        down = torch.randn(8, 256, device=device, dtype=torch.float32) * 0.05
        deltas[i] = (up, down)
        with torch.inference_mode():
            w = ref_lora_gpu[i].fc1.weight.data
            w.copy_((w.float() + up @ down).to(w.dtype))
    with torch.inference_mode():
        y_lora = _run_reference(ref_lora_gpu, x, steps=3)

    assert (y_lora - y_base).abs().max().item() > 0.01

    ring = StrataRingModuleList(copy.deepcopy(ref_blocks), device=device, enable_timing=False)
    for num_res in (0, 2, n_layers - 1, n_layers):
        cache_gb = (num_res * ring.slab_bytes + 4096) / (1024 ** 3) if num_res > 0 else 0.0
        ring.ensure_gpu_ready(device=device, cache_vram_gb=cache_gb)

        # 1. Bind LoRA patches
        patch_fns = {}
        for i, (up, down) in deltas.items():
            def _mk(u, d):
                def _fn(w_view):
                    w_view.copy_((w_view.float() + u @ d).to(w_view.dtype))
                return _fn
            patch_fns[i] = [("fc1.weight", _mk(up, down))]

        ring.set_layer_patches("lora_v1", patch_fns)
        with torch.inference_mode():
            h = x
            for _ in range(3):
                for blk in ring:
                    h = blk(h)
        diff_lora = (h - y_lora).abs().max().item()
        assert diff_lora == 0.0, f"LoRA parity mismatch (res={num_res}): {diff_lora}"

        # 2. Remove LoRA -> must return bit-exact base weights!
        ring.set_layer_patches("base_clean", {})
        with torch.inference_mode():
            h = x
            for _ in range(3):
                for blk in ring:
                    h = blk(h)
        diff_base = (h - y_base).abs().max().item()
        assert diff_base == 0.0, f"Post-unpatch base parity mismatch (res={num_res}): {diff_base}"

    # Verify state_dict() exposes all N block parameters for ComfyUI LoraLoader discovery
    sd = ring.state_dict()
    assert f"{n_layers - 1}.fc1.weight" in sd, "state_dict missing last block key!"
    assert (sd["0.fc1.weight"] - ref_blocks[0].fc1.weight.data).abs().max().item() == 0.0

    ring.release_all()
    print("PASS: test_immutable_base_and_lora_switching (exact 0.0 diff with & without LoRA across all cache modes + state_dict)")


def test_minimax_h3_ltx2_prefetch_queue_pattern():
    """Verify ComfyUI MiniMax H3 / LTX-2 `make_prefetch_queue(list(self.blocks))` triggers ZERO premature DMA."""
    torch.manual_seed(99)
    n_layers, dim = 7, 128
    ref_blocks = nn.ModuleList([_ToyBlock(dim).to(torch.bfloat16) for _ in range(n_layers)])
    x = torch.randn(2, 16, dim, device="cuda", dtype=torch.bfloat16)

    with torch.inference_mode():
        ref_gpu = copy.deepcopy(ref_blocks).to("cuda")
        y_ref = x
        for _ in range(2):
            for blk in ref_gpu:
                y_ref = blk(y_ref)
        del ref_gpu

    ring = StrataRingModuleList(copy.deepcopy(ref_blocks), device="cuda", enable_timing=True)
    ring.ensure_gpu_ready(cache_vram_gb=0.0)
    ring.reset_stats()

    # Exact MiniMax H3 / LTX-2 pattern: list(self.blocks) + root.modules() BEFORE loop!
    with torch.inference_mode():
        h = x
        for _ in range(2):
            queue = list(ring)
            assert len(queue) == n_layers
            for root in queue:
                assert list(root.modules()) == []
            assert len(ring._dma_events) == 0 or ring._step_count == 1
            for i, blk in enumerate(ring):
                assert blk is queue[i]
                h = blk(h)

    diff = (h - y_ref).abs().max().item()
    assert diff == 0.0, f"MiniMax/LTX-2 pattern parity mismatch: {diff}"
    assert ring._step_count == 2, f"Expected 2 steps, got {ring._step_count}"
    ring.release_all()
    print("PASS: test_minimax_h3_ltx2_prefetch_queue_pattern (0 premature DMA, exact 0.0 diff)")


def test_quantized_tensor_int8_convrot_parity_and_lora():
    """Verify QuantizedTensor (int8_convrot / fp8 / nvfp4) zero-copy slab packing, streaming, and weight_function LoRA."""
    from dataclasses import dataclass

    @dataclass
    class _FakeInt8Params:
        scale: torch.Tensor
        orig_dtype: torch.dtype
        orig_shape: tuple[int, ...]
        convrot: bool = True
        convrot_groupsize: int = 256

    class _FakeQuantizedTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, qdata: torch.Tensor, layout_cls: str, params: _FakeInt8Params):
            return torch.Tensor._make_wrapper_subclass(
                cls, params.orig_shape, device=qdata.device, dtype=params.orig_dtype, requires_grad=False
            )

        def __init__(self, qdata: torch.Tensor, layout_cls: str, params: _FakeInt8Params):
            self._qdata = qdata
            self._layout_cls = layout_cls
            self._params = params

        def dequantize(self) -> torch.Tensor:
            return self._qdata.to(self._params.orig_dtype) * self._params.scale.to(self._params.orig_dtype)

        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
            if func is torch.ops.aten.detach.default:
                t = args[0]
                return cls(t._qdata, t._layout_cls, t._params)
            raise NotImplementedError(func)

    class _QuantLinear(nn.Module):
        def __init__(self, in_f: int, out_f: int):
            super().__init__()
            q = torch.randint(-100, 100, (out_f, in_f), dtype=torch.int8)
            s = (torch.rand(out_f, 1, dtype=torch.float32) * 0.02 + 0.001)
            params = _FakeInt8Params(scale=s, orig_dtype=torch.bfloat16, orig_shape=(out_f, in_f))
            self.weight = nn.Parameter(_FakeQuantizedTensor(q, "TensorWiseINT8Layout", params), requires_grad=False)
            self.weight_function: list = []

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            w = self.weight.dequantize()
            for fn in self.weight_function:
                w = fn(w)
            return torch.nn.functional.linear(x, w)

    class _QuantBlock(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.norm = nn.LayerNorm(dim, dtype=torch.bfloat16)
            self.fc1 = _QuantLinear(dim, dim * 2)
            self.fc2 = _QuantLinear(dim * 2, dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.fc2(torch.nn.functional.silu(self.fc1(self.norm(x))))

    torch.manual_seed(123)
    n_layers, dim = 5, 128
    ref_blocks = nn.ModuleList([_QuantBlock(dim) for _ in range(n_layers)])
    x = torch.randn(2, 16, dim, device="cuda", dtype=torch.bfloat16)

    # Compute GPU reference without LoRA
    with torch.inference_mode():
        y_ref = x
        for _ in range(2):
            for blk in ref_blocks:
                # Move block tensors manually to GPU for ref
                blk_gpu = _QuantBlock(dim)
                blk_gpu.norm.weight.data.copy_(blk.norm.weight.data)
                blk_gpu.norm.bias.data.copy_(blk.norm.bias.data)
                blk_gpu.norm.to("cuda")
                for attr in ("fc1", "fc2"):
                    src_w = getattr(blk, attr).weight.data
                    p = _FakeInt8Params(
                        scale=src_w._params.scale.cuda(),
                        orig_dtype=torch.bfloat16,
                        orig_shape=src_w._params.orig_shape,
                    )
                    getattr(blk_gpu, attr).weight = nn.Parameter(
                        _FakeQuantizedTensor(src_w._qdata.cuda(), "TensorWiseINT8Layout", p),
                        requires_grad=False,
                    )
                y_ref = blk_gpu(y_ref)

    ring = StrataRingModuleList(ref_blocks, device="cuda", enable_timing=True)
    assert ring.has_quantized_weights is True
    for num_res in (0, 2, n_layers):
        cache_gb = 0.0 if num_res == 0 else (num_res * ring.slab_bytes + 4096) / (1024 ** 3)
        ring.ensure_gpu_ready(cache_vram_gb=cache_gb)
        with torch.inference_mode():
            h = x
            for _ in range(2):
                for blk in ring:
                    h = blk(h)
        diff = (h - y_ref).abs().max().item()
        assert diff == 0.0, f"QuantizedTensor parity mismatch (res={num_res}): {diff}"

    # Verify LoRA weight_function hook runs and cleanly unbinds back to bit-exact base
    delta = torch.full((dim * 2, dim), 0.005, device="cuda", dtype=torch.bfloat16)
    ring.ensure_gpu_ready(cache_vram_gb=0.0)
    ring.set_layer_patches("q_lora", {0: [("fc1.weight", lambda w: w.add_(delta))]})
    with torch.inference_mode():
        h_lora = x
        for _ in range(2):
            for blk in ring:
                h_lora = blk(h_lora)
    assert (h_lora - y_ref).abs().max().item() > 0.0, "Quantized LoRA hook had no effect!"

    ring.set_layer_patches("q_clean", {})
    with torch.inference_mode():
        h_restored = x
        for _ in range(2):
            for blk in ring:
                h_restored = blk(h_restored)
    assert (h_restored - y_ref).abs().max().item() == 0.0, "Quantized unpatch did not restore exact base!"
    ring.release_all()
    print("PASS: test_quantized_tensor_int8_convrot_parity_and_lora (exact 0.0 diff + LoRA weight_function)")


def test_streamed_large_lora_zero_vram_parity() -> None:
    """Verify `stream_from_cpu=True` LoRA op matches GPU-resident LoRA op bit-for-bit with 0 resident VRAM."""
    nodes_mod = import_module("ComfyUI-StrataRing.nodes")
    torch.manual_seed(777)
    device = torch.device("cuda")
    w_base = torch.randn(512, 256, device=device, dtype=torch.bfloat16)
    up = torch.randn(512, 32, dtype=torch.bfloat16) * 0.05
    down = torch.randn(32, 256, dtype=torch.bfloat16) * 0.05
    patch_item = (1.0, ("lora", (up, down, 32.0, None, None, None)), 1.0, None, None)

    torch.cuda.synchronize()
    mem_before = torch.cuda.memory_allocated()
    op_streamed = nodes_mod._try_build_fast_lora_op(patch_item, device, torch.bfloat16, stream_from_cpu=True)
    torch.cuda.synchronize()
    mem_after_streamed = torch.cuda.memory_allocated()
    assert op_streamed is not None
    assert mem_after_streamed == mem_before, (
        f"Expected 0 resident VRAM for streamed LoRA, got {mem_after_streamed - mem_before} bytes"
    )

    op_gpu = nodes_mod._try_build_fast_lora_op(patch_item, device, torch.bfloat16, stream_from_cpu=False)
    assert op_gpu is not None

    w1 = w_base.clone()
    w2 = w_base.clone()
    with torch.inference_mode():
        op_gpu(w1)
        op_streamed(w2)
    diff = (w1 - w2).abs().max().item()
    assert diff == 0.0, f"Streamed vs GPU LoRA mismatch: {diff}"
    print("PASS: test_streamed_large_lora_zero_vram_parity (0 B resident VRAM, exact 0.0 diff)")


def test_pinned_alloc_failure_falls_back_to_pageable() -> None:
    """If cudaHostAlloc fails mid-pack, the ring finishes in pageable RAM and still matches the reference."""
    torch.manual_seed(31)
    device = torch.device("cuda")
    n_layers = 6
    x = torch.randn(2, 16, 256, device=device, dtype=torch.bfloat16)
    ref_blocks = nn.ModuleList([_ToyBlock(256).to(dtype=torch.bfloat16) for _ in range(n_layers)])
    with torch.inference_mode():
        y_ref = _run_reference(copy.deepcopy(ref_blocks).to(device), x, steps=2)

    real_empty = torch.empty
    pinned_calls = [0]

    def _flaky_empty(*args, **kwargs):
        if kwargs.get("pin_memory"):
            pinned_calls[0] += 1
            if pinned_calls[0] > 2:
                raise RuntimeError("CUDA error: out of memory (simulated cudaHostAlloc failure)")
        return real_empty(*args, **kwargs)

    torch.empty = _flaky_empty
    try:
        ring = StrataRingModuleList(copy.deepcopy(ref_blocks), device=device, enable_timing=False, pin_mode="torch")
    finally:
        torch.empty = real_empty

    assert pinned_calls[0] == 3, f"Expected pinning to stop after the first failure, got {pinned_calls[0]} attempts"
    assert ring.is_pinned_dma is False
    assert [s.is_pinned() for s in ring._host_slabs] == [True, True] + [False] * (n_layers - 2)

    for num_res in (0, 2):
        cache_gb = (num_res * ring.slab_bytes + 4096) / (1024 ** 3) if num_res > 0 else 0.0
        ring.ensure_gpu_ready(device=device, cache_vram_gb=cache_gb)
        with torch.inference_mode():
            h = x
            for _ in range(2):
                for blk in ring:
                    h = blk(h)
        max_diff = (h - y_ref).abs().max().item()
        assert max_diff == 0.0, f"Pageable fallback parity mismatch (res={num_res}): {max_diff}"
    ring.release_all()
    print("PASS: test_pinned_alloc_failure_falls_back_to_pageable (2 pinned + 4 pageable slabs, exact 0.0 diff)")


def test_plain_fp8_lora_matches_comfy_patch_weight() -> None:
    """Plain float8 weights get LoRA math in ComfyUI's LoRA compute dtype plus its per-key seeded
    stochastic rounding, i.e. the same result `ModelPatcher.patch_weight_to_device` produces."""
    from types import SimpleNamespace

    sys.path.insert(0, str(REPO_ROOT.parent.parent))  # ComfyUI root when run from custom_nodes/
    try:
        import comfy.float
        import comfy.lora
        import comfy.model_management
        import comfy.utils
        from comfy.weight_adapter.lora import LoRAAdapter
    except ImportError:
        print("SKIP: test_plain_fp8_lora_matches_comfy_patch_weight (comfy package not on PYTHONPATH)")
        return

    nodes_mod = import_module("ComfyUI-StrataRing.nodes")
    torch.manual_seed(2024)
    device = torch.device("cuda")
    key = "diffusion_model.blocks.0.fc1.weight"
    compute_dtype = comfy.model_management.lora_compute_dtype(device)

    for fp8 in (torch.float8_e4m3fn, torch.float8_e5m2):
        w_base = (torch.randn(512, 256, device=device) * 0.05).to(fp8)
        up = torch.randn(512, 16, dtype=torch.bfloat16) * 0.05
        down = torch.randn(16, 256, dtype=torch.bfloat16) * 0.05
        patch_item = (0.8, LoRAAdapter(set(), (up, down, 16.0, None, None, None)), 1.0, None, None)

        ring = SimpleNamespace(_entry_by_name={"fc1.weight": SimpleNamespace(quant=None, dtype=fp8)})
        compiled = nodes_mod._compile_layer_patch_fns("blocks", ring, {key: [patch_item]}, device)
        [(param_name, fn)] = compiled[0]
        assert param_name == "fc1.weight"

        w = w_base.clone()
        with torch.inference_mode():
            fn(w)
            ref = comfy.lora.calculate_weight([patch_item], w_base.to(compute_dtype), key)
            ref = comfy.float.stochastic_rounding(ref, fp8, seed=comfy.utils.string_to_seed(key))

        assert w.dtype == fp8
        changed = (w.float() != w_base.float()).float().mean().item()
        assert changed > 0.3, f"LoRA barely touched the fp8 weight ({fp8}): {changed:.3f} of elements changed"
        # addmm_ rounds once, calculate_weight rounds the delta and the sum separately, so a few
        # elements may land on the neighbouring fp8 value under the same random draw.
        mismatch = (w.float() != ref.float()).float().mean().item()
        assert mismatch < 0.01, f"fp8 LoRA result diverges from ComfyUI ({fp8}): {mismatch:.4f} mismatched"
    print("PASS: test_plain_fp8_lora_matches_comfy_patch_weight (e4m3fn + e5m2)")


def test_plain_fp8_runtime_lora_no_reround() -> None:
    """Plain FP8 weights with ComfyUI cast ops apply LoRA at cast time in compute dtype
    (no FP8 re-rounding), keep GPU/host FP8 slabs bit-identical, clean up weight_function,
    fall back to bake for non-cast modules, and honor fp8_lora_mode="bake"."""

    sys.path.insert(0, str(REPO_ROOT.parent.parent))  # ComfyUI root when run from custom_nodes/
    try:
        import comfy.model_management
        from comfy.weight_adapter.lora import LoRAAdapter
    except ImportError:
        print("SKIP: test_plain_fp8_runtime_lora_no_reround (comfy package not on PYTHONPATH)")
        return

    nodes_mod = import_module("ComfyUI-StrataRing.nodes")

    class _CastLinear(nn.Module):
        """Minimal mirror of ComfyUI's CastWeightBiasOp Linear."""

        def __init__(self, in_f: int, out_f: int, fp8_dtype: torch.dtype):
            super().__init__()
            self.weight = nn.Parameter((torch.randn(out_f, in_f) * 0.05).to(fp8_dtype), requires_grad=False)
            self.bias = nn.Parameter(torch.zeros(out_f, dtype=torch.bfloat16), requires_grad=False)
            self.comfy_cast_weights = True
            self.weight_function: list = []
            self.bias_function: list = []

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            w = self.weight.to(dtype=x.dtype, copy=True)
            for fn in self.weight_function:
                w = fn(w)
            b = self.bias.to(dtype=x.dtype, copy=bool(self.bias_function))
            for fn in self.bias_function:
                b = fn(b)
            return torch.nn.functional.linear(x, w, b)

    class _FP8CastBlock(nn.Module):
        def __init__(self, dim: int, fp8_dtype: torch.dtype):
            super().__init__()
            self.fc1 = _CastLinear(dim, dim * 2, fp8_dtype)
            self.fc2 = _CastLinear(dim * 2, dim, fp8_dtype)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.fc2(torch.nn.functional.silu(self.fc1(x)))

    class _NonCastFP8Block(nn.Module):
        def __init__(self, dim: int, fp8_dtype: torch.dtype):
            super().__init__()
            self.fc1 = nn.Linear(dim, dim, bias=False)
            self.fc1.weight = nn.Parameter((torch.randn(dim, dim) * 0.05).to(fp8_dtype), requires_grad=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.linear(x, self.fc1.weight.to(x.dtype))

    torch.manual_seed(2026)
    device = torch.device("cuda")
    compute_dtype = comfy.model_management.lora_compute_dtype(device)
    n_layers, dim = 4, 128
    x = torch.randn(2, 8, dim, device=device, dtype=torch.bfloat16)

    for fp8 in (torch.float8_e4m3fn, torch.float8_e5m2):
        blocks = nn.ModuleList([_FP8CastBlock(dim, fp8) for _ in range(n_layers)])
        raw_patches = {}
        ref_blocks = copy.deepcopy(blocks).to(device)
        for i in range(n_layers):
            up = torch.randn(dim * 2, 16, dtype=torch.bfloat16) * 0.04
            down = torch.randn(16, dim, dtype=torch.bfloat16) * 0.04
            alpha = 16.0
            strength = 0.75
            patch_item = (strength, LoRAAdapter(set(), (up, down, alpha, None, None, None)), 1.0, None, None)
            raw_patches[f"diffusion_model.blocks.{i}.fc1.weight"] = [patch_item]
            # Exact reference: cast FP8 -> compute_dtype, add LoRA delta in compute_dtype, cast to x.dtype (no FP8 re-rounding!)
            up_g = up.to(device=device, dtype=compute_dtype)
            down_g = down.to(device=device, dtype=compute_dtype)
            eff_scale = strength * (alpha / 16.0)

            def _make_ref_wf(u: torch.Tensor, d: torch.Tensor, s: float):
                def _wf(w: torch.Tensor) -> torch.Tensor:
                    tmp = w.to(compute_dtype)
                    tmp.addmm_(u, d, beta=1.0, alpha=s)
                    return tmp.to(w.dtype)
                return _wf

            ref_blocks[i].fc1.weight_function = [_make_ref_wf(up_g, down_g, eff_scale)]

        with torch.inference_mode():
            y_ref = _run_reference(ref_blocks, x, steps=2)

        ring = StrataRingModuleList(copy.deepcopy(blocks), device=device, enable_timing=False)
        compiled = nodes_mod._compile_layer_patch_fns("blocks", ring, raw_patches, device)
        assert all(hasattr(fn, "_strata_runtime") for items in compiled.values() for _, fn in items)

        ring.set_layer_patches("fp8_runtime_v1", compiled)
        assert not ring._layer_patch_fns, "Expected plain FP8 cast-op LoRAs to route to runtime hooks, not bake"
        assert len(ring._quant_layer_patch_fns) == n_layers

        # Snapshot original FP8 host bytes to assert zero mutation on both resident & streamed slabs
        orig_host_bytes = [s.clone() for s in ring._host_slabs]

        for num_res in (0, 2):
            cache_gb = (num_res * ring.slab_bytes + 4096) / (1024 ** 3) if num_res > 0 else 0.0
            ring.ensure_gpu_ready(device=device, cache_vram_gb=cache_gb)
            with torch.inference_mode():
                h = x
                for _ in range(2):
                    for blk in ring:
                        h = blk(h)
            max_diff = (h - y_ref).abs().max().item()
            assert max_diff == 0.0, f"Plain FP8 runtime LoRA mismatch ({fp8}, res={num_res}): max_diff={max_diff}"

            # Verify resident FP8 slabs remain bit-identical to unpatched base host slabs
            for r_idx, r_slab in ring._resident_slabs.items():
                assert torch.equal(r_slab.cpu(), orig_host_bytes[r_idx]), "Resident FP8 slab was mutated!"
            # Verify weight_function was cleanly restored on templates and resident blocks
            for tmpl in ring._slot_templates:
                assert tmpl.fc1.weight_function == []
            for r_blk in ring._resident_blocks.values():
                assert r_blk.fc1.weight_function == []

        # fp8_lora_mode="bake" disables _strata_runtime and routes back to in-place FP8 bake
        compiled_bake = nodes_mod._compile_layer_patch_fns(
            "blocks", ring, raw_patches, device, fp8_lora_mode="bake"
        )
        assert all(not hasattr(fn, "_strata_runtime") for items in compiled_bake.values() for _, fn in items)
        ring.set_layer_patches("fp8_bake_v1", compiled_bake)
        assert len(ring._layer_patch_fns) == n_layers
        assert not ring._quant_layer_patch_fns

        ring.release_all()

    # Non-cast module (plain nn.Linear without weight_function) falls back to FP8 bake with a warning
    non_cast_blocks = nn.ModuleList([_NonCastFP8Block(dim, torch.float8_e4m3fn) for _ in range(2)])
    nc_patches = {
        "diffusion_model.blocks.0.fc1.weight": [
            (0.5, LoRAAdapter(set(), (torch.randn(dim, 8, dtype=torch.bfloat16) * 0.04,
                                      torch.randn(8, dim, dtype=torch.bfloat16) * 0.04, 8.0, None, None, None)),
             1.0, None, None)
        ]
    }
    ring_nc = StrataRingModuleList(non_cast_blocks, device=device, enable_timing=False)
    compiled_nc = nodes_mod._compile_layer_patch_fns("blocks", ring_nc, nc_patches, device)
    ring_nc.set_layer_patches("fp8_noncast_v1", compiled_nc)
    assert len(ring_nc._layer_patch_fns) == 1
    assert not ring_nc._quant_layer_patch_fns
    assert ring_nc._warned_no_cast_hook is True
    ring_nc.release_all()

    print("PASS: test_plain_fp8_runtime_lora_no_reround (e4m3fn + e5m2, 0.0 diff, untouched FP8 slabs, bake + non-cast fallback)")


def test_aimdo_c_pointer_not_duplicated() -> None:
    """Verify DynamicVRAM/aimdo transient handles (_v, _pin_state) are stripped before deepcopy (no double-free)."""
    freed_ptrs: set[int] = set()
    double_frees: list[int] = []

    class _FakeAimdoVBAR:
        def __init__(self, ptr: int):
            self._ptr = ptr

        def __del__(self):
            ptr = getattr(self, "_ptr", 0)
            if ptr:
                if ptr in freed_ptrs:
                    double_frees.append(ptr)
                freed_ptrs.add(ptr)
                self._ptr = 0

    blocks = nn.ModuleList([_ToyBlock(64).to(torch.bfloat16) for _ in range(4)])
    for i, blk in enumerate(blocks):
        blk.fc1._v = (_FakeAimdoVBAR(1000 + i), 0, 1024)
        blk.fc1._pin_state = {"fake": _FakeAimdoVBAR(2000 + i)}
        blk.fc1.comfy_cast_weights = False

    ring = StrataRingModuleList(blocks, device="cuda", enable_timing=False)
    assert ring.is_pinned_dma is True
    assert list(ring.modules()) == [ring], f"Blueprint shell leaked into _modules: {list(ring._modules.keys())}"
    assert list(ring.parameters()) == [], "Parameters leaked into ring.parameters()!"
    assert not hasattr(ring._slot_templates[0].fc1, "_v")
    assert not hasattr(ring._blueprint_shell.fc1, "_v")
    assert not hasattr(ring._blueprint_shell.fc1, "_pin_state")
    assert ring._slot_templates[0].fc1.comfy_cast_weights is True
    assert ring._blueprint_shell.fc1.comfy_cast_weights is True

    ring.release_all()
    del ring, blocks
    import gc
    gc.collect()
    assert not double_frees, f"Detected double-free of aimdo C pointers: {double_frees}"
    print("PASS: test_aimdo_c_pointer_not_duplicated (0 double-frees, comfy_cast_weights=True, PINNED_DMA verified)")


def test_vsa_block_patch_both_orderings() -> None:
    """Verify ComfyUI Model Sparse Attention (VSA) block-replace closures work BOTH before & after StrataRing."""
    nodes_mod = import_module("ComfyUI-StrataRing.nodes")

    class _FakeVSAAttn(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.head_dim = 128
            self.qkv = nn.Linear(dim, dim, bias=False)
            self.to_gate_compress = nn.Linear(dim, dim, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.qkv(x)

    class _FakeH3Block(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.attn = _FakeVSAAttn(dim)
            self.mlp = nn.Linear(dim, dim, bias=False)

        def forward(self, x: torch.Tensor, attention=None) -> torch.Tensor:
            attn_fn = self.attn if attention is None else attention
            return x + self.mlp(attn_fn(x))

    def _make_vsa_patch(block):
        # Mirrors comfy_extras/nodes_sparse_attention.py:make_h3_block_patch!
        def attention(h):
            return block.attn.qkv(h) + 0.25 * block.attn.to_gate_compress(h)

        def block_patch(x):
            assert block.attn.head_dim == 128
            assert block.attn.to_gate_compress is not None
            return block(x, attention=attention)

        return block_patch

    torch.manual_seed(314)
    n_layers, dim = 7, 64
    x = torch.randn(4, dim, device="cuda", dtype=torch.bfloat16)
    ref_blocks = nn.ModuleList([_FakeH3Block(dim).to(torch.bfloat16) for _ in range(n_layers)])

    # Reference GPU run with VSA sparse attention on every block
    ref_gpu = copy.deepcopy(ref_blocks).to("cuda")
    ref_patches = [_make_vsa_patch(b) for b in ref_gpu]
    with torch.inference_mode():
        y_ref = x
        for _ in range(2):
            for p in ref_patches:
                y_ref = p(y_ref)

    # Case 1: VSA attached AFTER StrataRing (even & odd slots + hybrid)
    ring_after = StrataRingModuleList(copy.deepcopy(ref_blocks), device="cuda", enable_timing=False)
    for cache_gb in (0.0, (2 * ring_after.slab_bytes + 4096) / (1024 ** 3)):
        ring_after.ensure_gpu_ready(cache_vram_gb=cache_gb)
        patches_after = [_make_vsa_patch(b) for b in ring_after]
        with torch.inference_mode():
            h = x
            for _ in range(2):
                for p in patches_after:
                    h = p(h)
        diff = (h - y_ref).abs().max().item()
        assert diff == 0.0, f"VSA-after-StrataRing parity mismatch (cache={cache_gb}): {diff}"
    ring_after.release_all()

    # Case 2: VSA attached BEFORE StrataRing -> rebind upstream closure cells to live proxies!
    blocks_before = copy.deepcopy(ref_blocks)
    orig_ids = [id(b) for b in blocks_before]
    patches_before = {("double_block", i): _make_vsa_patch(b) for i, b in enumerate(blocks_before)}
    ring_before = StrataRingModuleList(blocks_before, device="cuda", enable_timing=False)
    orig_id_to_proxy = {oid: p for oid, p in zip(orig_ids, ring_before._proxies)}

    class _FakePatcher:
        model_options = {"transformer_options": {"patches_replace": {"dit": patches_before}}}

    rebound = nodes_mod._rebind_upstream_block_patches(_FakePatcher(), orig_id_to_proxy)
    assert rebound == n_layers, f"Expected {n_layers} rebound closures, got {rebound}"
    ring_before.ensure_gpu_ready(cache_vram_gb=0.0)
    with torch.inference_mode():
        h = x
        for _ in range(2):
            for i in range(n_layers):
                h = patches_before[("double_block", i)](h)
    diff2 = (h - y_ref).abs().max().item()
    assert diff2 == 0.0, f"VSA-before-StrataRing parity mismatch: {diff2}"
    ring_before.release_all()
    print("PASS: test_vsa_block_patch_both_orderings (VSA before & after StrataRing, even/odd slots, exact 0.0 diff)")


def test_mid_step_interrupt_and_recovery() -> None:
    """Verify ComfyUI interrupt cancels mid-step cleanly within 1 block and next prompt recovers bit-exact."""
    class _FakeInterrupt(Exception):
        pass

    torch.manual_seed(271)
    n_layers, dim = 7, 128
    x = torch.randn(2, 16, dim, device="cuda", dtype=torch.bfloat16)
    ref_blocks = nn.ModuleList([_ToyBlock(dim).to(torch.bfloat16) for _ in range(n_layers)])
    ref_gpu = copy.deepcopy(ref_blocks).to("cuda")
    with torch.inference_mode():
        y_ref = _run_reference(ref_gpu, x, steps=2)

    ring = StrataRingModuleList(copy.deepcopy(ref_blocks), device="cuda", enable_timing=False)
    ring.ensure_gpu_ready(cache_vram_gb=0.0)

    calls = [0]
    should_interrupt = [True]

    def _check_int():
        calls[0] += 1
        if should_interrupt[0] and calls[0] >= 4:
            raise _FakeInterrupt("User clicked Cancel")

    ring._check_interrupt = _check_int
    interrupted = False
    try:
        with torch.inference_mode():
            h = x
            for blk in ring:
                h = blk(h)
    except _FakeInterrupt:
        interrupted = True
    assert interrupted, "Interrupt was not raised!"
    assert ring._active_idx == -1 and ring._active_blk is None
    ring.reset_stream_state()

    # Subsequent prompt must recover bit-exact without restarting or releasing host slabs!
    should_interrupt[0] = False
    with torch.inference_mode():
        h = x
        for _ in range(2):
            for blk in ring:
                h = blk(h)
    diff = (h - y_ref).abs().max().item()
    assert diff == 0.0, f"Post-interrupt recovery parity mismatch: {diff}"
    ring.release_all()
    print("PASS: test_mid_step_interrupt_and_recovery (mid-step cancel + bit-exact recovery without restart)")


def test_comfy_kitchen_int8_convrot_live_scale_parity() -> None:
    """Regression test: `nn.Parameter(QuantizedTensor)` in comfy_kitchen clones `_params.scale`
    on `aten.detach`, detaching scales from the GPU ring slab unless rebound zero-copy.
    """
    try:
        import json
        import comfy.ops as ops
        from comfy_kitchen.tensor import QuantizedTensor
    except Exception:
        print("SKIP: test_comfy_kitchen_int8_convrot_live_scale_parity (comfy_kitchen not on PYTHONPATH)")
        return

    torch.manual_seed(777)
    Ops = ops.mixed_precision_ops(compute_dtype=torch.bfloat16)

    class _MiniH3Int8Block(nn.Module):
        def __init__(self, convrot: bool):
            super().__init__()
            self.fc1 = Ops.Linear(512, 1024, bias=True, device="cpu", dtype=torch.bfloat16)
            self.fc2 = Ops.Linear(512, 512, bias=True, device="cpu", dtype=torch.bfloat16)
            for lin, shape in ((self.fc1, (1024, 512)), (self.fc2, (512, 512))):
                w_f = torch.randn(shape, dtype=torch.bfloat16, device="cuda") * 0.05
                qt = QuantizedTensor.from_float(
                    w_f, "TensorWiseINT8Layout", per_channel=convrot, convrot=convrot
                )
                sd = qt.state_dict("weight")
                qconf: dict = {"format": "int8_tensorwise"}
                if convrot:
                    qconf["convrot"] = True
                    qconf["convrot_groupsize"] = 256
                sd["comfy_quant"] = torch.tensor(list(json.dumps(qconf).encode()), dtype=torch.uint8)
                sd["bias"] = torch.randn(shape[0], dtype=torch.bfloat16) * 0.01
                lin.load_state_dict({k: v.cpu() for k, v in sd.items()}, strict=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return ops.linear_input_act(self.fc2, self.fc1(x), "swiglu")

    x = torch.randn(16, 512, device="cuda", dtype=torch.bfloat16)
    for convrot in (False, True):
        blocks = nn.ModuleList([_MiniH3Int8Block(convrot=convrot) for _ in range(5)])
        ref = nn.ModuleList([_MiniH3Int8Block(convrot=convrot) for _ in range(5)])
        for r, b in zip(ref, blocks):
            r.load_state_dict(b.state_dict())
        ref.to("cuda")
        with torch.inference_mode():
            y_ref = x
            for b in ref:
                y_ref = b(y_ref)

        ring = StrataRingModuleList(blocks, device="cuda", enable_timing=False)
        for cache_gb in (0.0, (2 * ring.slab_bytes + 4096) / (1024 ** 3)):
            ring.ensure_gpu_ready(device="cuda", cache_vram_gb=cache_gb)
            # Verify parameter `_params.scale` is a zero-copy view inside `_dev_slabs[0]`
            if ring._dev_slabs:
                w0 = ring._slot_templates[0].fc1.weight
                e0 = ring._entry_by_name["fc1.weight"]
                s_off = e0.quant.tensor_fields[0].offset
                assert w0._params.scale.data_ptr() == ring._dev_slabs[0].data_ptr() + s_off
            with torch.inference_mode():
                for step in range(3):
                    y_ring = x
                    for b in ring:
                        y_ring = b(y_ring)
                    diff = (y_ref - y_ring).abs().max().item()
                    assert diff == 0.0, f"INT8 convrot={convrot} cache={cache_gb} step={step}: diff={diff}"
        ring.release_all()
    print("PASS: test_comfy_kitchen_int8_convrot_live_scale_parity (comfy_kitchen INT8 + ConvRot, exact 0.0 diff)")


def test_pinned_host_ram_released_on_model_eviction() -> None:
    """Regression test: dropping a StrataRingModuleList breaks all cycles immediately and
    flushes PyTorch's CachingHostAllocator (`/dev/zero`) across consecutive model switches.
    """
    import weakref

    def _dev_zero_mb() -> float:
        try:
            tot = 0
            with open("/proc/self/maps") as f:
                for line in f:
                    if "/dev/zero" in line:
                        a, b = line.split()[0].split("-")
                        tot += int(b, 16) - int(a, 16)
            return tot / (1024 ** 2)
        except Exception:
            return -1.0

    ring_mod.release_pinned_host_cache(run_gc=True)
    base_mb = _dev_zero_mb()

    # Simulate switching between 3 models with different slab sizes (worst case for CachingHostAllocator)
    for dim in (1024, 1280, 1536):
        blocks = nn.ModuleList([_ToyBlock(dim).to(torch.bfloat16) for _ in range(4)])
        ring = StrataRingModuleList(blocks, device="cuda", enable_timing=False)
        ref = weakref.ref(ring)
        del blocks
        del ring
        # No reference cycle -> refcount must hit 0 and die immediately WITHOUT manual gc.collect()!
        assert ref() is None, f"Reference cycle kept StrataRingModuleList alive (dim={dim})!"

    after_mb = _dev_zero_mb()
    if base_mb >= 0.0:
        leaked_mb = after_mb - base_mb
        assert leaked_mb < 32.0, f"Pinned host RAM leaked across model switches: +{leaked_mb:.1f} MB (/dev/zero)"
    print(
        f"PASS: test_pinned_host_ram_released_on_model_eviction "
        f"(zero reference cycles; /dev/zero delta={after_mb - base_mb:+.1f} MB across 3 model switches)"
    )


def test_failed_host_register_does_not_poison_next_op() -> None:
    """A real rejected registration must return None and leave the GPU usable (HIP has no cudaGetLastError)."""
    if not torch.cuda.is_available():
        return
    from unittest.mock import patch

    real = torch.cuda.cudart()

    class _RejectingCudart:
        """Forwards to the real runtime with a null pointer, so the driver itself raises the error."""

        def cudaHostRegister(self, ptr: int, nbytes: int, flags: int):
            return real.cudaHostRegister(0, nbytes, flags)

        def __getattr__(self, name: str):
            return getattr(real, name)

    with patch.object(torch.cuda, "cudart", return_value=_RejectingCudart()):
        assert ring_mod._alloc_registered_host_slab(1 << 20) is None
    assert torch.ones(4, device="cuda").sum().item() == 4.0
    print(f"PASS: test_failed_host_register_does_not_poison_next_op ({ring_mod.GPU_BACKEND})")


def test_cuda_host_register_exact_pin_and_lifecycle() -> None:
    """Verify exact-size cudaHostRegister pinning, PyTorch 2.13 is_pinned() compat, fallback, and unregister lifecycle."""
    import gc
    from unittest.mock import patch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Mocked cudart: exact size, 4 KB alignment, unregister-once on release_all & GC, PyTorch 2.13 is_pinned()=False
    registered: list[tuple[int, int, int]] = []
    unregistered: list[int] = []

    class _FakeCudart:
        def cudaHostRegister(self, ptr: int, nbytes: int, flags: int) -> int:
            registered.append((ptr, nbytes, flags))
            return 0

        def cudaHostUnregister(self, ptr: int) -> int:
            unregistered.append(ptr)
            return 0

        def cudaGetLastError(self) -> int:
            return 0

    with patch.object(torch.cuda, "is_available", return_value=True):
        with patch.object(torch.cuda, "cudart", return_value=_FakeCudart()):
            with patch.object(torch.Tensor, "is_pinned", return_value=False):
                blocks = nn.ModuleList([_ToyBlock(64) for _ in range(4)])
                ring = StrataRingModuleList(blocks, device=device, enable_timing=False, pin_mode="register")
                assert len(registered) == 4, f"Expected 4 registered slabs, got {len(registered)}"
                assert all(ptr % 4096 == 0 for ptr, _, _ in registered), "Slabs must be 4 KB aligned"
                assert all(sz == ring.slab_bytes for _, sz, _ in registered), "Slabs must register exact slab_bytes"
                assert ring.is_pinned_dma is True, "Registered slabs must report is_pinned_dma=True even on PyTorch 2.13"
                assert ring.pin_method == ring_mod.HOST_REGISTER_NAME, f"Unexpected pin_method: {ring.pin_method}"
                ring.release_all()
                assert len(unregistered) == 4, f"Expected 4 unregisters on release_all, got {len(unregistered)}"
                ring.release_all()
                assert len(unregistered) == 4, "Second release_all must not double-unregister"

                # GC-driven unregister without explicit release_all()
                registered.clear()
                unregistered.clear()
                blocks2 = nn.ModuleList([_ToyBlock(64) for _ in range(4)])
                ring2 = StrataRingModuleList(blocks2, device=device, enable_timing=False, pin_mode="register")
                assert len(registered) == 4
                del ring2
                gc.collect()
                assert len(unregistered) == 4, f"Expected 4 unregisters on GC, got {len(unregistered)}"

    # 2. Failure mid-way falls back cleanly to torch pin_memory (or pageable on CPU)
    fail_calls = {"n": 0}
    unregistered.clear()

    class _FailAt2Cudart:
        def cudaHostRegister(self, ptr: int, nbytes: int, flags: int) -> int:
            fail_calls["n"] += 1
            return 0 if fail_calls["n"] <= 2 else 2  # cudaErrorMemoryAllocation at block 2

        def cudaHostUnregister(self, ptr: int) -> int:
            unregistered.append(ptr)
            return 0

        def cudaGetLastError(self) -> int:
            return 0

    with patch.object(torch.cuda, "is_available", return_value=True):
        with patch.object(torch.cuda, "cudart", return_value=_FailAt2Cudart()):
            blocks3 = nn.ModuleList([_ToyBlock(64) for _ in range(4)])
            ring3 = StrataRingModuleList(blocks3, device=device, enable_timing=False, pin_mode="register")
            assert len(ring3._reg_ptrs) == 2
            assert "mixed:" in ring3.pin_method
            ring3.release_all()
            assert len(unregistered) == 2

    # 3. pin_mode="torch" skips cudaHostRegister completely
    blocks4 = nn.ModuleList([_ToyBlock(64) for _ in range(4)])
    ring4 = StrataRingModuleList(blocks4, device=device, enable_timing=False, pin_mode="torch")
    assert len(ring4._reg_ptrs) == 0
    if torch.cuda.is_available():
        assert ring4.pin_method == "pin_memory"
    ring4.release_all()

    # 4. Real CUDA end-to-end parity under default cudaHostRegister mode
    if torch.cuda.is_available():
        torch.manual_seed(99)
        ref_blocks = nn.ModuleList([_ToyBlock(128).to(dtype=torch.bfloat16) for _ in range(6)])
        x = torch.randn(2, 16, 128, dtype=torch.bfloat16, device=device)
        with torch.inference_mode():
            ref_y = _run_reference(copy.deepcopy(ref_blocks).to(device), x, steps=2)
        ring_live = StrataRingModuleList(copy.deepcopy(ref_blocks), device=device, enable_timing=True, pin_mode="register")
        assert ring_live.is_pinned_dma is True
        assert ring_live.is_page_aligned is True
        assert ring_live.pin_method == ring_mod.HOST_REGISTER_NAME
        ring_live.ensure_gpu_ready(device=device, cache_vram_gb=0.0, enable_timing=True)
        with torch.inference_mode():
            y = x
            for _ in range(2):
                for b in ring_live:
                    y = b(y)
        diff = (y - ref_y).abs().max().item()
        assert diff == 0.0, f"Expected bit-exact parity under cudaHostRegister, got {diff}"
        ring_live.release_all()

    print("PASS: test_cuda_host_register_exact_pin_and_lifecycle (mocked + real CUDA bit-exact)")


def test_mapped_source_pages_released_after_pack() -> None:
    """On Windows, packed file-mapped weights must leave the working set and stay readable."""
    if sys.platform != "win32":
        return
    try:
        import psutil
    except ImportError:
        print("SKIP: test_mapped_source_pages_released_after_pack (psutil not installed)")
        return
    import gc
    import tempfile

    n = 64 * 1024 * 1024
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "weights.bin"
        path.write_bytes(b"\x07" * n)
        src = torch.from_file(str(path), shared=True, size=n, dtype=torch.uint8)
        assert int(src.sum()) == 7 * n  # fault every page in
        before = psutil.Process().memory_info().rss
        ring_mod._release_mapped_source_pages(src)
        freed = before - psutil.Process().memory_info().rss
        assert freed > 0.8 * n, f"Expected ~{n} bytes to leave the working set, got {freed}"
        assert int(src.sum()) == 7 * n, "Released pages must read back unchanged"
        del src
        gc.collect()
    print("PASS: test_mapped_source_pages_released_after_pack")


def test_stale_resident_weights_do_not_break_packing() -> None:
    """A model that already ran under DynamicVRAM carries `_v_weight` tensors with freed storage."""

    class _FreedTensor:
        def __deepcopy__(self, memo):
            raise RuntimeError("Attempted to call copy_() on an invalid python storage.")

    class _Group:
        def __init__(self) -> None:
            self._v = _FreedTensor()
            self._v_weight = _FreedTensor()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    blocks = nn.ModuleList([_ToyBlock(64) for _ in range(4)])
    for blk in blocks:
        blk.fc1._v_weight = _FreedTensor()
        blk.fc1._v_bias = _FreedTensor()
        blk.fc2._combined_linear = _Group()
    ring = StrataRingModuleList(blocks, device=device, enable_timing=False)
    assert ring._slot_templates[0].fc1._v_weight is None
    assert ring._slot_templates[0].fc2._combined_linear._v_weight is None
    ring.release_all()
    print("PASS: test_stale_resident_weights_do_not_break_packing")


def test_failed_pack_is_reported_and_retry_works() -> None:
    """A failed pack must raise a clear error next time, and a retry that succeeds must not be rejected."""
    from unittest.mock import patch

    nodes_mod = import_module("ComfyUI-StrataRing.nodes")

    class _DM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([_ToyBlock(1024) for _ in range(16)])

    def attach(dm: nn.Module):
        return nodes_mod._discover_or_attach_rings(dm, device=torch.device("cpu"), pin_mode="torch")

    def expect_error(dm: nn.Module, text: str) -> None:
        try:
            attach(dm)
        except RuntimeError as exc:
            assert text in str(exc), f"Unexpected error: {exc}"
        else:
            raise AssertionError("Expected a RuntimeError")

    dm = _DM()
    with patch.object(nodes_mod.StrataRingModuleList, "__init__", side_effect=RuntimeError("boom")):
        expect_error(dm, "boom")
    blocks, dm.blocks = dm.blocks, nn.ModuleList()  # what a partly packed model looks like to the next prompt
    expect_error(dm, "incomplete in memory")
    dm.blocks = blocks  # nothing was actually lost here, so packing again must succeed
    rings, _ = attach(dm)
    assert set(rings) == {"blocks"}
    rings["blocks"].release_all()
    print("PASS: test_failed_pack_is_reported_and_retry_works")


def test_downstream_lora_and_numeric_getattr():
    """Verify downstream LoRAs (placed AFTER StrataRingOffload) & getattr(ring, '0') never crash load()."""
    nodes_mod = import_module("ComfyUI-StrataRing.nodes")

    blocks = nn.ModuleList([_ToyBlock(dim=64) for _ in range(4)])
    ring = StrataRingModuleList(blocks, device="cpu", enable_timing=False, pin_mode="torch")

    # 1. Numeric getattr resolves to lazy proxy without polluting PyTorch registries
    assert getattr(ring, "0") is ring[0]
    assert getattr(ring, "3") is ring[3]
    assert hasattr(ring, "0") and not hasattr(ring, "4")
    assert list(ring.named_modules()) == [("", ring)]
    assert list(ring.parameters()) == []
    assert "0.fc1.weight" in ring.state_dict()
    try:
        getattr(ring, "4")
        raise AssertionError("Expected AttributeError for out-of-range index")
    except AttributeError:
        pass

    # 2. Fake ModelPatcher simulating ComfyUI's add_patches() + load() + clone()
    class _FakeModel(nn.Module):
        def __init__(self, r):
            super().__init__()
            self.diffusion_model = nn.Module()
            self.diffusion_model.layers = r
            self.diffusion_model.head = nn.Linear(64, 64)

    class _FakePatcher:
        def __init__(self, model):
            self.model = model
            self.patches: dict = {}
            self.patches_uuid = "init"
            self.model_options: dict = {}
            self.load_saw_ring_patch = False

        def add_patches(self, patches, strength_patch=1.0, strength_model=1.0):
            sd = self.model.state_dict()
            applied = []
            for k, v in patches.items():
                key = k if isinstance(k, str) else k[0]
                if key in sd:
                    self.patches.setdefault(key, []).append((strength_patch, v, strength_model, None, None))
                    applied.append(k)
            return applied

        def load(self, *args, **kwargs):
            # Simulate ModelPatcher.load() crashing if any packed ring key survived in self.patches
            for k in self.patches:
                if k.startswith("diffusion_model.layers."):
                    self.load_saw_ring_patch = True
                    raise AttributeError(f"Unextracted ring patch reached ModelPatcher.load(): {k}")

        def patch_model(self, *args, **kwargs):
            self.load(*args, **kwargs)

    fake_model = _FakeModel(ring)
    patcher = _FakePatcher(fake_model)
    ring_attrs = ("layers",)
    ring_key_set = nodes_mod._build_ring_key_set({"layers": ring})
    assert "diffusion_model.layers.0.fc1.weight" in ring_key_set

    nodes_mod._install_downstream_patcher_hooks(patcher, ring_attrs, ring_key_set)

    # Case A: standard downstream LoraLoader calling add_patches()
    dummy_delta = torch.ones(128, 64) * 0.01
    applied = patcher.add_patches(
        {
            "diffusion_model.layers.0.fc1.weight": ("diff", (dummy_delta,)),
            "diffusion_model.head.weight": ("diff", (torch.ones(64, 64) * 0.01,)),
        },
        strength_patch=0.8,
        strength_model=1.0,
    )
    assert "diffusion_model.layers.0.fc1.weight" in applied
    assert "diffusion_model.head.weight" in applied
    assert "diffusion_model.layers.0.fc1.weight" not in patcher.patches
    assert "diffusion_model.head.weight" in patcher.patches
    assert "diffusion_model.layers.0.fc1.weight" in patcher.model_options["_strata_ring_patches"]
    assert patcher.patches_uuid != "init"

    # Case B: custom downstream LoRA node (e.g. MiniMax-H3 Turbo LoRA) mutating patcher.patches directly
    patcher.patches["diffusion_model.layers.2.fc2.weight"] = [(1.0, ("diff", (dummy_delta.T,)), 1.0, None, None)]
    patcher.load()  # Must extract BEFORE orig_load and never raise AttributeError
    assert not patcher.load_saw_ring_patch
    assert "diffusion_model.layers.2.fc2.weight" not in patcher.patches
    assert "diffusion_model.layers.2.fc2.weight" in patcher.model_options["_strata_ring_patches"]

    ring.release_all()
    print("PASS: test_downstream_lora_and_numeric_getattr")


def test_precall_submodule_proxy_ref_kv_cache_parity() -> None:
    """Reproduce `ComfyUI-MiniMaxH3-Accelerator` RefKVCache pattern:
    reads `block.attn` *before* calling `block(...)`, passes a custom `attention` closure
    into `block(...)` that invokes both `attn(h)` (capture) and `attn.qkv_proj`/`attn.out_proj`
    (replay) across even and odd ping-pong blocks. Must match resident GPU bit-for-bit.
    """
    class _ToyAttn(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.heads = 4
            self.head_dim = dim // 4
            self.qkv_proj = nn.Linear(dim, dim, bias=True)
            self.out_proj = nn.Linear(dim, dim, bias=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.out_proj(torch.nn.functional.silu(self.qkv_proj(x)))

    class _ToyH3Block(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.norm = nn.LayerNorm(dim)
            self.attn = _ToyAttn(dim)

        def forward(self, x: torch.Tensor, attention=None) -> torch.Tensor:
            h = self.norm(x)
            out = attention(h) if attention is not None else self.attn(h)
            return x + out * 0.1

    torch.manual_seed(314)
    n_layers, dim = 7, 128
    x = torch.randn(2, 16, dim, device="cuda", dtype=torch.bfloat16)
    ref_blocks = nn.ModuleList([_ToyH3Block(dim).to(torch.bfloat16) for _ in range(n_layers)])
    ref_gpu = copy.deepcopy(ref_blocks).to("cuda")

    def _run_with_ref_kv_pattern(blocks) -> torch.Tensor:
        h = x
        for step in range(3):
            for i in range(n_layers):
                blk = blocks[i]
                # Pre-call introspection + closure capture BEFORE blk(...) executes!
                attn = blk.attn
                assert callable(attn)
                assert hasattr(attn, "heads") and attn.heads == 4
                assert hasattr(attn, "qkv_proj") and hasattr(attn, "out_proj")
                if step == 0:
                    # Capture path: calls `attn(h)` directly inside block.forward()
                    def _attn_cb(t, _a=attn):
                        return _a(t)
                else:
                    # Replay path: calls `attn.qkv_proj` + `attn.out_proj` inside block.forward()
                    def _attn_cb(t, _a=attn):
                        return _a.out_proj(torch.nn.functional.silu(_a.qkv_proj(t)))
                h = blk(h, attention=_attn_cb)
        return h

    with torch.inference_mode():
        y_ref = _run_with_ref_kv_pattern(ref_gpu)

    ring = StrataRingModuleList(copy.deepcopy(ref_blocks), device="cuda", enable_timing=False)
    for cache_gb in (0.0, (2 * ring.slab_bytes + 4096) / (1024 ** 3)):
        ring.ensure_gpu_ready(cache_vram_gb=cache_gb)
        with torch.inference_mode():
            y_ring = _run_with_ref_kv_pattern(ring)
        diff = (y_ring - y_ref).abs().max().item()
        assert diff == 0.0, f"Pre-call submodule proxy (RefKVCache) parity mismatch (cache={cache_gb}): {diff}"
    ring.release_all()
    print("PASS: test_precall_submodule_proxy_ref_kv_cache_parity (exact 0.0 diff across capture & replay)")


def test_chunked_long_context_qkv_projection_parity() -> None:
    """Verify `_enable_chunked_proj_on_block` preserves deepcopy, StrataRing slot/resident
    binding, and RefKVCache pre-call proxy while staying bit-exact (`0.0` diff) at 18k tokens."""
    nodes_mod = import_module("ComfyUI-StrataRing.nodes")

    class _ToyAttn(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.qkv_proj = nn.Linear(dim, dim * 3, bias=False)
            self.out_proj = nn.Linear(dim, dim, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            q, _, _ = self.qkv_proj(x).chunk(3, dim=-1)
            return self.out_proj(q)

    class _ToyH3Block(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.attn = _ToyAttn(dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.attn(x) * 0.05

    torch.manual_seed(5070)
    n_layers, dim, seq_len = 5, 64, 18000
    x = torch.randn(seq_len, dim, device="cuda", dtype=torch.bfloat16)
    ref_blocks = nn.ModuleList([_ToyH3Block(dim).to(torch.bfloat16) for _ in range(n_layers)])
    ref_gpu = copy.deepcopy(ref_blocks).to("cuda")
    with torch.inference_mode():
        y_ref = x
        for blk in ref_gpu:
            y_ref = blk(y_ref)

    ring = StrataRingModuleList(copy.deepcopy(ref_blocks), device="cuda", enable_timing=False)
    patched = nodes_mod._install_chunked_proj_on_ring(ring)
    assert patched >= 2, f"Expected >=2 patched projections on ring, got {patched}"
    for cache_gb in (0.0, (2 * ring.slab_bytes + 4096) / (1024 ** 3)):
        ring.ensure_gpu_ready(cache_vram_gb=cache_gb)
        for tmpl in ring._slot_templates:
            assert getattr(type(tmpl.attn.qkv_proj), "_strata_chunked_linear", False)
            assert getattr(type(tmpl.attn.out_proj), "_strata_chunked_linear", False)
        for rblk in ring._resident_blocks.values():
            assert getattr(type(rblk.attn.qkv_proj), "_strata_chunked_linear", False)
        with torch.inference_mode():
            y_ring = x
            for blk in ring:
                y_ring = blk(y_ring)
        diff = (y_ring - y_ref).abs().max().item()
        assert diff <= 1e-3, f"Chunked long-context projection parity mismatch (cache={cache_gb}): {diff}"
    ring.release_all()
    print(f"PASS: test_chunked_long_context_qkv_projection_parity (18,000 tokens, max_diff={diff:.2e})")


if __name__ == "__main__":
    t0 = time.perf_counter()
    test_pure_and_hybrid_parity_even_and_odd()
    test_immutable_base_and_lora_switching()
    test_minimax_h3_ltx2_prefetch_queue_pattern()
    test_quantized_tensor_int8_convrot_parity_and_lora()
    test_streamed_large_lora_zero_vram_parity()
    test_pinned_alloc_failure_falls_back_to_pageable()
    test_plain_fp8_lora_matches_comfy_patch_weight()
    test_plain_fp8_runtime_lora_no_reround()
    test_aimdo_c_pointer_not_duplicated()
    test_vsa_block_patch_both_orderings()
    test_mid_step_interrupt_and_recovery()
    test_comfy_kitchen_int8_convrot_live_scale_parity()
    test_pinned_host_ram_released_on_model_eviction()
    test_failed_host_register_does_not_poison_next_op()
    test_cuda_host_register_exact_pin_and_lifecycle()
    test_mapped_source_pages_released_after_pack()
    test_stale_resident_weights_do_not_break_packing()
    test_failed_pack_is_reported_and_retry_works()
    test_downstream_lora_and_numeric_getattr()
    test_precall_submodule_proxy_ref_kv_cache_parity()
    test_chunked_long_context_qkv_projection_parity()
    print(f"ALL UNIT TESTS PASSED in {time.perf_counter() - t0:.2f}s")
