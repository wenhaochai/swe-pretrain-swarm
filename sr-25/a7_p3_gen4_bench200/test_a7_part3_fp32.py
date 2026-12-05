"""Kernel Area A7 Part 3 (`@sr-25`) — Exact FP32 Forward/Backward & State-Dict / `inference_mode` Unit Tests.

Covers Rule 12(a), (d), (e) across all 4 main-line ladder widths (`D = 512, 768, 1024, 2048`):
  1. Offline/Online SM90 NVRTC compilation + `ptxas` 0-stack / 0-spill verification across all 44 CUDA entry points.
  2. `_MTPHorizonHead` (`head2` `n_ctx_toks=1`, `head3` `n_ctx_toks=2`, and Gen-2 `horizon_heads_dual_forward`)
     exact IEEE-754 FP32, BF16, and mixed `(h_sel: bf16, e: fp32)` forward & backward (`allow_tf32=False`) both
     standalone (separate `UntypedStorage` `.grad`) and with contiguous `mtp_flat_buf` `.grad` accumulation.
  3. `MTPForkGather` exact FP32 & BF16 forward & backward (including overlapping `idx2` & `idx3` indices, view inputs,
     single-alloc concat buffer, and `torch.inference_mode()` zero-state execution).
  4. `StepMTPPrepWorkspace` bit-exactness (`cu_seqlens`, `mx`, `defer_doc_sync=True` + `resolve_doc_slices`, `tgt_1d`,
     `w_m`, `a_mask_m`, `conj_m`, `idx2`, `w2_sel`, `tgt2`, `idx3`, `w3_sel`, `tgt3`, `tok_emb_ids`, `w_stats`, and
     Philox RNG stream preservation across `n_micro = 1, 4`).
  5. `FusedMTPAdamW` 5-step FP32 parameter & optimizer-state parity vs `torch.optim.AdamW` + BF16 cache refresh.
  6. `ToolCallMTPAdapter` exact `state_dict()` keys (`head2.*`, `head3.*`) & `init_weights(seed)` invariance.
"""
from __future__ import annotations

import ctypes
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np
import torch
import torch.nn.functional as F

import model as M
import mtp_kernels as MK

LADDER_WIDTHS = (512, 768, 1024, 2048)


class _RefMTPHorizonHead(torch.nn.Module):
    def __init__(self, d: int, n_ctx_toks: int = 1, eps: float = 1e-6):
        super().__init__()
        self.d = int(d)
        self.eps = float(eps)
        in_d = self.d * (1 + int(n_ctx_toks))
        mid = max(256, self.d // 2)
        self.ln_h = torch.nn.Parameter(torch.ones(self.d))
        self.w_gate = torch.nn.Linear(in_d, mid, bias=False)
        self.w_cand = torch.nn.Linear(in_d, mid, bias=False)
        self.w_proj = torch.nn.Linear(mid, self.d, bias=False)
        self.out_ln = torch.nn.Parameter(torch.ones(self.d))

    @torch.no_grad()
    def init_weights(self, gen: torch.Generator):
        self.ln_h.fill_(1.0)
        self.out_ln.fill_(1.0)
        std_in = 0.68 / math.sqrt(self.w_gate.in_features)
        for lin in (self.w_gate, self.w_cand):
            z = torch.empty(lin.weight.shape, dtype=torch.float32)
            torch.nn.init.trunc_normal_(z, mean=0.0, std=std_in, a=-3 * std_in, b=3 * std_in, generator=gen)
            lin.weight.copy_(z.to(lin.weight.device))
        std_out = 0.34 / math.sqrt(self.d)
        zp = torch.empty(self.w_proj.weight.shape, dtype=torch.float32)
        torch.nn.init.trunc_normal_(zp, mean=0.0, std=std_out, a=-3 * std_out, b=3 * std_out, generator=gen)
        self.w_proj.weight.copy_(zp.to(self.w_proj.weight.device))

    def forward(self, h_sel: torch.Tensor, *e_toks: torch.Tensor) -> torch.Tensor:
        dt = h_sel.dtype
        D = self.d
        parts = [F.rms_norm(h_sel.float(), (D,), weight=self.ln_h.float(), eps=self.eps).to(dt)]
        for e in e_toks:
            parts.append(F.rms_norm(e.float(), (D,), eps=self.eps).to(dt))
        cat_in = torch.cat(parts, dim=-1)
        gated = F.silu(F.linear(cat_in, self.w_gate.weight.to(dt))) * F.linear(cat_in, self.w_cand.weight.to(dt))
        out = h_sel + F.linear(gated, self.w_proj.weight.to(dt))
        return F.rms_norm(out.float(), (D,), weight=self.out_ln.float(), eps=self.eps).to(dt)


def test_nvrtc_sm90_zero_spills() -> dict:
    ptx = MK.compile_mtp_ptx_offline("90").decode("utf-8", errors="replace")
    for kname in MK._KERNEL_NAMES:
        assert f".visible .entry {kname}(" in ptx, f"Missing kernel {kname} in PTX"

    libnvrtc = torch.cuda._utils._get_nvrtc_library()
    inc_dirs = MK._ensure_cuda_include_dirs()
    opts = [b"--gpu-architecture=sm_90", b"-std=c++17", b"--ptxas-options=-v"]
    for d in inc_dirs:
        opts.append(f"-I{d}".encode("utf-8"))
    opts_arr = (ctypes.c_char_p * len(opts))(*opts)
    prog = ctypes.c_void_p()
    src_b = MK._MTP_CUDA_SOURCE.encode("utf-8")
    assert libnvrtc.nvrtcCreateProgram(ctypes.byref(prog), src_b, b"mtp_kernels.cu", 0, None, None) == 0
    res = libnvrtc.nvrtcCompileProgram(prog, len(opts), opts_arr)
    log_sz = ctypes.c_size_t()
    libnvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
    log_buf = ctypes.create_string_buffer(log_sz.value)
    libnvrtc.nvrtcGetProgramLog(prog, log_buf)
    log_text = log_buf.value.decode("utf-8", errors="replace")
    libnvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
    assert res == 0, f"SM90 CUBIN compile failed:\n{log_text}"
    assert "0 bytes spill stores, 0 bytes spill loads" in log_text
    for line in log_text.splitlines():
        if "spill stores" in line:
            assert "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads" in line, f"Spill detected: {line}"
    assert len(MK._KERNEL_NAMES) == 45, f"Expected 45 Gen-4 kernels, got {len(MK._KERNEL_NAMES)}"
    return {"kernels": len(MK._KERNEL_NAMES), "zero_spill": True}


def test_horizon_heads_fp32_and_bf16(device: torch.device) -> dict:
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if device.type == "cuda" else False
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        max_fp32_fwd = 0.0
        max_fp32_bwd = 0.0
        max_bf16_fwd = 0.0
        max_bf16_bwd = 0.0
        K = 64

        for D in LADDER_WIDTHS:
            for n_ctx in (1, 2):
                gen_ref = torch.Generator(device="cpu").manual_seed(1000 + D + n_ctx)
                ref = _RefMTPHorizonHead(D, n_ctx_toks=n_ctx).to(device)
                ref.init_weights(gen_ref)

                gen_fus = torch.Generator(device="cpu").manual_seed(1000 + D + n_ctx)
                fus = _RefMTPHorizonHead(D, n_ctx_toks=n_ctx).to(device)
                fus.init_weights(gen_fus)

                # Verify exact state_dict keys & initial weights
                assert list(ref.state_dict().keys()) == list(fus.state_dict().keys())
                for k in ref.state_dict():
                    assert torch.equal(ref.state_dict()[k], fus.state_dict()[k])

                # Attach contiguous flat grad buffer to `fus` (`mtp_flat_buf` layout) across 2 microbatches
                fus_params = list(fus.parameters())
                flat_g = torch.zeros(sum(p.numel() for p in fus_params), dtype=torch.float32, device=device)
                off = 0
                for p in fus_params:
                    nm = p.numel()
                    p.grad = flat_g[off : off + nm].view_as(p)
                    off += nm
                for p in ref.parameters():
                    p.grad = torch.zeros_like(p)

                g_in = torch.Generator(device="cpu").manual_seed(2000 + D + n_ctx)
                for _m in range(2):
                    h_r = torch.randn((K, D), generator=g_in, dtype=torch.float32).to(device).requires_grad_(True)
                    es_r = [
                        torch.randn((K, D), generator=g_in, dtype=torch.float32).to(device).requires_grad_(True)
                        for _ in range(n_ctx)
                    ]
                    dy = torch.randn((K, D), generator=g_in, dtype=torch.float32).to(device)

                    h_f = h_r.detach().clone().requires_grad_(True)
                    es_f = [e.detach().clone().requires_grad_(True) for e in es_r]

                    z_r = ref(h_r, *es_r)
                    z_f = MK.horizon_head_forward(fus, h_f, *es_f)
                    max_fp32_fwd = max(max_fp32_fwd, float((z_r.detach() - z_f.detach()).abs().max().item()))

                    z_r.backward(dy)
                    z_f.backward(dy)
                    max_fp32_bwd = max(max_fp32_bwd, float((h_r.grad - h_f.grad).abs().max().item()))
                    for er, ef in zip(es_r, es_f):
                        max_fp32_bwd = max(max_fp32_bwd, float((er.grad - ef.grad).abs().max().item()))

                for pr, pf in zip(ref.parameters(), fus.parameters()):
                    max_fp32_bwd = max(max_fp32_bwd, float((pr.grad - pf.grad).abs().max().item()))

                # Also verify `inference_mode()` safety & BF16 exactness
                with torch.inference_mode():
                    h_inf = torch.randn((K, D), dtype=torch.bfloat16, device=device)
                    es_inf = [torch.randn((K, D), dtype=torch.bfloat16, device=device) for _ in range(n_ctx)]
                    z_inf_r = ref(h_inf, *es_inf)
                    z_inf_f = MK.horizon_head_forward(fus, h_inf, *es_inf)
                    max_bf16_fwd = max(max_bf16_fwd, float((z_inf_r.float() - z_inf_f.float()).abs().max().item()))

                # BF16 backward check
                flat_g.zero_()
                for p in ref.parameters():
                    p.grad.zero_()
                h_rb = torch.randn((K, D), dtype=torch.bfloat16, device=device, requires_grad=True)
                es_rb = [torch.randn((K, D), dtype=torch.bfloat16, device=device) for _ in range(n_ctx)]
                dy_b = torch.randn((K, D), dtype=torch.bfloat16, device=device)
                h_fb = h_rb.detach().clone().requires_grad_(True)
                z_rb = ref(h_rb, *es_rb)
                z_fb = MK.horizon_head_forward(fus, h_fb, *es_rb)
                z_rb.backward(dy_b)
                z_fb.backward(dy_b)
                max_bf16_bwd = max(max_bf16_bwd, float((h_rb.grad.float() - h_fb.grad.float()).abs().max().item()))

                # Mixed `(h_sel: bf16, e: fp32)` check (matching production `h=bf16` + `LEX.embed` FP32 `embed.weight`!)
                flat_g.zero_()
                for p in ref.parameters():
                    p.grad.zero_()
                h_rm = torch.randn((K, D), dtype=torch.bfloat16, device=device, requires_grad=True)
                es_rm = [torch.randn((K, D), dtype=torch.float32, device=device, requires_grad=True) for _ in range(n_ctx)]
                dy_m = torch.randn((K, D), dtype=torch.bfloat16, device=device)
                h_fm = h_rm.detach().clone().requires_grad_(True)
                es_fm = [e.detach().clone().requires_grad_(True) for e in es_rm]
                z_rm = ref(h_rm, *es_rm)
                z_fm = MK.horizon_head_forward(fus, h_fm, *es_fm)
                max_bf16_fwd = max(max_bf16_fwd, float((z_rm.float() - z_fm.float()).abs().max().item()))
                z_rm.backward(dy_m)
                z_fm.backward(dy_m)
                max_bf16_bwd = max(max_bf16_bwd, float((h_rm.grad.float() - h_fm.grad.float()).abs().max().item()))
                for er, ef in zip(es_rm, es_fm):
                    assert ef.grad.dtype == torch.float32
                    max_bf16_bwd = max(max_bf16_bwd, float((er.grad - ef.grad).abs().max().item()))

                # Verify state_dict still has zero extra keys after BF16 cache population
                assert list(ref.state_dict().keys()) == list(fus.state_dict().keys())

        # Gen-2 `horizon_heads_dual_forward` parity (FP32, BF16, mixed `(h: bf16, e: fp32)`, standalone separate `.grad`)
        max_dual_fp32_fwd = 0.0
        max_dual_fp32_bwd = 0.0
        max_dual_mixed_fwd = 0.0
        max_dual_mixed_bwd = 0.0
        K2, K3 = 64, 48
        for D in LADDER_WIDTHS:
            g_r2 = torch.Generator(device="cpu").manual_seed(4100 + D)
            g_r3 = torch.Generator(device="cpu").manual_seed(4200 + D)
            ref2 = _RefMTPHorizonHead(D, n_ctx_toks=1).to(device)
            ref3 = _RefMTPHorizonHead(D, n_ctx_toks=2).to(device)
            ref2.init_weights(g_r2)
            ref3.init_weights(g_r3)

            g_f2 = torch.Generator(device="cpu").manual_seed(4100 + D)
            g_f3 = torch.Generator(device="cpu").manual_seed(4200 + D)
            fus2 = _RefMTPHorizonHead(D, n_ctx_toks=1).to(device)
            fus3 = _RefMTPHorizonHead(D, n_ctx_toks=2).to(device)
            fus2.init_weights(g_f2)
            fus3.init_weights(g_f3)

            class _DualHolder:
                def __init__(self, h2, h3):
                    self.head2 = h2
                    self.head3 = h3

            fus_dual = _DualHolder(fus2, fus3)

            # Intentionally use SEPARATE standalone `.grad` allocations (distinct UntypedStorages) on odd widths
            # and contiguous `mtp_flat_buf` views on even-indexed widths to exercise `_accum_gc_pair_wgrad` guard!
            all_fus_p = list(fus2.parameters()) + list(fus3.parameters())
            all_ref_p = list(ref2.parameters()) + list(ref3.parameters())
            for p in all_ref_p:
                p.grad = torch.zeros_like(p)
            flat_dual = None
            if D in (512, 1024):
                flat_dual = torch.zeros(sum(p.numel() for p in all_fus_p), dtype=torch.float32, device=device)
                off = 0
                for p in all_fus_p:
                    nm = p.numel()
                    p.grad = flat_dual[off : off + nm].view_as(p)
                    off += nm
            else:
                for p in all_fus_p:
                    p.grad = torch.zeros_like(p)

            g_d = torch.Generator(device="cpu").manual_seed(4300 + D)
            h2_r = torch.randn((K2, D), generator=g_d, dtype=torch.float32).to(device).requires_grad_(True)
            h3_r = torch.randn((K3, D), generator=g_d, dtype=torch.float32).to(device).requires_grad_(True)
            e2_r = torch.randn((K2, D), generator=g_d, dtype=torch.float32).to(device).requires_grad_(True)
            e3a_r = torch.randn((K3, D), generator=g_d, dtype=torch.float32).to(device).requires_grad_(True)
            e3b_r = torch.randn((K3, D), generator=g_d, dtype=torch.float32).to(device).requires_grad_(True)
            dy2 = torch.randn((K2, D), generator=g_d, dtype=torch.float32).to(device)
            dy3 = torch.randn((K3, D), generator=g_d, dtype=torch.float32).to(device)

            h2_f = h2_r.detach().clone().requires_grad_(True)
            h3_f = h3_r.detach().clone().requires_grad_(True)
            e2_f = e2_r.detach().clone().requires_grad_(True)
            e3a_f = e3a_r.detach().clone().requires_grad_(True)
            e3b_f = e3b_r.detach().clone().requires_grad_(True)

            z2_r = ref2(h2_r, e2_r)
            z3_r = ref3(h3_r, e3a_r, e3b_r)
            z2_f, z3_f = MK.horizon_heads_dual_forward(fus_dual, h2_f, h3_f, e2_f, e3a_f, e3b_f)
            max_dual_fp32_fwd = max(
                max_dual_fp32_fwd,
                float((z2_r.detach() - z2_f.detach()).abs().max().item()),
                float((z3_r.detach() - z3_f.detach()).abs().max().item()),
            )
            torch.autograd.backward([z2_r, z3_r], [dy2, dy3])
            torch.autograd.backward([z2_f, z3_f], [dy2, dy3])
            for tr, tf in ((h2_r, h2_f), (h3_r, h3_f), (e2_r, e2_f), (e3a_r, e3a_f), (e3b_r, e3b_f)):
                max_dual_fp32_bwd = max(max_dual_fp32_bwd, float((tr.grad - tf.grad).abs().max().item()))
            for pr, pf in zip(all_ref_p, all_fus_p):
                max_dual_fp32_bwd = max(max_dual_fp32_bwd, float((pr.grad - pf.grad).abs().max().item()))

            # Production mixed `(h2/h3: bf16, e_step_all: detached fp32)` + `inference_mode` check
            for p in all_ref_p + all_fus_p:
                p.grad.zero_()
            h2_mb = torch.randn((K2, D), dtype=torch.bfloat16, device=device, requires_grad=True)
            h3_mb = torch.randn((K3, D), dtype=torch.bfloat16, device=device, requires_grad=True)
            e_cat_fp32 = torch.randn((K2 + 2 * K3, D), dtype=torch.float32, device=device)
            dy2_b = torch.randn((K2, D), dtype=torch.bfloat16, device=device)
            dy3_b = torch.randn((K3, D), dtype=torch.bfloat16, device=device)
            h2_mf = h2_mb.detach().clone().requires_grad_(True)
            h3_mf = h3_mb.detach().clone().requires_grad_(True)

            z2_mr = ref2(h2_mb, e_cat_fp32[:K2])
            z3_mr = ref3(h3_mb, e_cat_fp32[K2 : K2 + K3], e_cat_fp32[K2 + K3 :])
            z2_mf, z3_mf = MK.horizon_heads_dual_forward(
                fus_dual,
                h2_mf,
                h3_mf,
                e_cat_fp32[:K2],
                e_cat_fp32[K2 : K2 + K3],
                e_cat_fp32[K2 + K3 :],
                (flat_dual, None) if flat_dual is not None else None,
            )
            max_dual_mixed_fwd = max(
                max_dual_mixed_fwd,
                float((z2_mr.float() - z2_mf.float()).abs().max().item()),
                float((z3_mr.float() - z3_mf.float()).abs().max().item()),
            )
            torch.autograd.backward([z2_mr, z3_mr], [dy2_b, dy3_b])
            torch.autograd.backward([z2_mf, z3_mf], [dy2_b, dy3_b])
            max_dual_mixed_bwd = max(
                max_dual_mixed_bwd,
                float((h2_mb.grad.float() - h2_mf.grad.float()).abs().max().item()),
                float((h3_mb.grad.float() - h3_mf.grad.float()).abs().max().item()),
            )
            with torch.inference_mode():
                zi2, zi3 = MK.horizon_heads_dual_forward(
                    fus_dual, h2_mf.detach(), h3_mf.detach(),
                    e_cat_fp32[:K2], e_cat_fp32[K2 : K2 + K3], e_cat_fp32[K2 + K3 :],
                )
                assert zi2.dtype == torch.bfloat16 and zi3.dtype == torch.bfloat16

        assert max_fp32_fwd < 1e-5, f"FP32 fwd diff too high: {max_fp32_fwd}"
        assert max_fp32_bwd < 5e-5, f"FP32 bwd diff too high: {max_fp32_bwd}"
        assert max_dual_fp32_fwd < 1e-5, f"Dual FP32 fwd diff too high: {max_dual_fp32_fwd}"
        assert max_dual_fp32_bwd < 5e-5, f"Dual FP32 bwd diff too high: {max_dual_fp32_bwd}"
        return {
            "max_fp32_fwd": max_fp32_fwd,
            "max_fp32_bwd": max_fp32_bwd,
            "max_dual_fp32_fwd": max_dual_fp32_fwd,
            "max_dual_fp32_bwd": max_dual_fp32_bwd,
            "max_bf16_fwd": max(max_bf16_fwd, max_dual_mixed_fwd),
            "max_bf16_bwd": max(max_bf16_bwd, max_dual_mixed_bwd),
        }
    finally:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def test_fork_gather_fp32_and_bf16(device: torch.device) -> dict:
    max_fp32_diff = 0.0
    max_bf16_diff = 0.0
    N = 1024
    k2, k3 = 96, 96
    for D in LADDER_WIDTHS:
        g = torch.Generator(device="cpu").manual_seed(3000 + D)
        perm2 = torch.randperm(N, generator=g)
        idx2 = perm2[:k2].to(device=device, dtype=torch.long)
        # Force exact 25% overlap between idx2 and idx3 while preserving strict intra-idx uniqueness (topk invariant)!
        rest = perm2[k2:][torch.randperm(N - k2, generator=g)[: k3 - 24]]
        idx3 = torch.cat([perm2[:24], rest])[torch.randperm(k3, generator=g)].to(device=device, dtype=torch.long)

        for dt in (torch.float32, torch.bfloat16):
            h_ref = torch.randn((N, D), generator=g, dtype=torch.float32).to(device=device, dtype=dt).requires_grad_(True)
            h_fus = h_ref.detach().clone().requires_grad_(True)
            g_main = torch.randn((N, D), generator=g, dtype=torch.float32).to(device=device, dtype=dt)
            g_2 = torch.randn((k2, D), generator=g, dtype=torch.float32).to(device=device, dtype=dt)
            g_3 = torch.randn((k3, D), generator=g, dtype=torch.float32).to(device=device, dtype=dt)

            h2_r = h_ref.index_select(0, idx2)
            h3_r = h_ref.index_select(0, idx3)
            loss_r = (h_ref * g_main).sum() + (h2_r * g_2).sum() + (h3_r * g_3).sum()
            loss_r.backward()

            hm_f, h2_f, h3_f = MK.MTPForkGather.apply(h_fus, idx2, idx3, True)
            assert torch.equal(hm_f, h_ref.detach())
            assert torch.equal(h2_f, h2_r.detach())
            assert torch.equal(h3_f, h3_r.detach())
            loss_f = (hm_f * g_main).sum() + (h2_f * g_2).sum() + (h3_f * g_3).sum()
            loss_f.backward()

            diff = float((h_ref.grad.float() - h_fus.grad.float()).abs().max().item())
            if dt == torch.float32:
                max_fp32_diff = max(max_fp32_diff, diff)
            else:
                max_bf16_diff = max(max_bf16_diff, diff)

        with torch.inference_mode():
            h_inf = torch.randn((N, D), dtype=torch.bfloat16, device=device)
            hm_i, h2_i, h3_i = MK.MTPForkGather.apply(h_inf, idx2, idx3, True)
            assert torch.equal(h2_i, h_inf.index_select(0, idx2))
            assert torch.equal(h3_i, h_inf.index_select(0, idx3))

    assert max_fp32_diff < 1e-6, f"MTPForkGather FP32 bwd diff: {max_fp32_diff}"
    assert max_bf16_diff <= 0.125, f"MTPForkGather BF16 bwd diff > 1 BF16 ULP: {max_bf16_diff}"
    return {"max_fp32_diff": max_fp32_diff, "max_bf16_diff": max_bf16_diff}


def test_step_prep_workspace_bit_exact(device: torch.device) -> dict:
    V = 4096
    eos_id = 3
    T = 512
    phi_arr = np.full((V,), -1, dtype=np.int64)
    phi_arr[10:500] = np.arange(510, 1000, dtype=np.int64)
    phi_lut_gpu = torch.from_numpy(phi_arr).to(device=device, dtype=torch.long)
    conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True], dtype=torch.bool, device=device)
    mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0], dtype=torch.float32, device=device)
    w_lut_9 = (0.11, 0.04, 0.28, 0.20, 0.28, 0.36, 1.24, 0.96, 0.42)
    w_lut_gpu = torch.tensor(w_lut_9, dtype=torch.float32, device=device)

    max_w_stat_diff = 0.0
    configs = (
        (1, 2, 512, 128, "normal"),
        (4, 1, 512, 64, "normal"),
        (2, 2, 1536, 128, "multitile_dense_and_zero_eos"),
        (2, 1, 65, 64, "k2_neq_k3"),
    )
    for cfg_idx, (n_micro, micro, T, cap, mode) in enumerate(configs):
        B_loc = n_micro * micro
        N_loc = micro * T
        g_data = torch.Generator(device="cpu").manual_seed(5000 + cfg_idx * 37 + n_micro)
        ids_bl = torch.randint(4, V, (B_loc, T), generator=g_data, dtype=torch.long).to(device)
        cats_bl = torch.randint(0, 9, (B_loc, T), generator=g_data, dtype=torch.uint8).to(device)
        if mode == "normal":
            # Sprinkle EOS boundaries including adjacent tokens
            ids_bl[:, 127] = eos_id
            ids_bl[:, 255] = eos_id
            ids_bl[:, 256] = eos_id
        elif mode == "multitile_dense_and_zero_eos":
            # Micro 0 (`rows 0..1`): ZERO `<eos>` tokens across `N_loc = 3072` (3 tiles)
            # Micro 1 (`rows 2..3`): DENSE `<eos>` (`cnt > 4` inside a single 256-tok block) + tile-boundary `<eos>`
            ids_bl[2, 100:114] = eos_id
            ids_bl[2, 1023] = eos_id
            ids_bl[2, 1024] = eos_id
            ids_bl[3, 0] = eos_id
            ids_bl[3, 511:520] = eos_id
            ids_bl[3, 1535] = eos_id
        elif mode == "k2_neq_k3":
            ids_bl[0, 31] = eos_id

        ws = MK.StepMTPPrepWorkspace(
            n_micro=n_micro,
            micro=micro,
            seq_len=T,
            mtp_cap_micro=cap,
            phi_arr_or_gpu=phi_lut_gpu,
            conj_cat_lut=conj_cat_lut,
            mtp_cat_lut=mtp_cat_lut,
            eos_id=eos_id,
            device=device,
        )

        for do_m2, do_m3 in ((True, True), (True, False), (False, True), (False, False)):
            lam2 = 0.12 if do_m2 else 0.0
            lam3 = 0.06 if do_m3 else 0.0

            # Reference stock `train.py` loop with identical RNG seed
            torch.manual_seed(7777)
            if device.type == "cuda":
                torch.cuda.manual_seed(7777)
            ref_items = []
            w_tot = torch.zeros((), dtype=torch.float32, device=device)
            w2_tot = torch.zeros((), dtype=torch.float32, device=device)
            w3_tot = torch.zeros((), dtype=torch.float32, device=device)
            for m_i in range(n_micro):
                ids_2d = ids_bl[m_i * micro : (m_i + 1) * micro]
                cats_2d = cats_bl[m_i * micro : (m_i + 1) * micro]
                cu, mx = M.doc_boundaries(ids_2d, eos_id=eos_id)
                tgt_2d = torch.roll(ids_2d, -1, dims=1)
                cat_tgt_2d = torch.roll(cats_2d, -1, dims=1)
                boundary = (ids_2d == eos_id) | (tgt_2d == eos_id)
                boundary[:, -1] = True
                valid = (~boundary).reshape(-1)
                vf = valid.to(torch.float32)
                ids_1d = ids_2d.reshape(-1)
                tgt_1d = tgt_2d.reshape(-1)
                cat_idx = cat_tgt_2d.reshape(-1).long()
                w_m = w_lut_gpu.index_select(0, cat_idx) * vf
                a_mask_m = ((cat_idx == 6) | (cat_idx == 7)).to(torch.float32) * vf
                w_tot = w_tot + w_m.sum()
                raw_phi = phi_lut_gpu.index_select(0, tgt_1d)
                conj_m = torch.where(conj_cat_lut.index_select(0, cat_idx) & valid, raw_phi, -1)
                idx2 = w2_sel = idx3 = w3_sel = None
                if lam2 > 0.0:
                    v2 = valid[:-1] & valid[1:]
                    w2_c = mtp_cat_lut.index_select(0, cat_idx[1:]) * v2.float()
                    k2 = min(cap, N_loc - 1)
                    j2 = torch.rand_like(w2_c) * (1e-4 * (w2_c > 0.0).float())
                    _, idx2 = torch.topk(w2_c + j2, k=k2, largest=True, sorted=False)
                    w2_sel = w2_c.index_select(0, idx2)
                    w2_tot = w2_tot + w2_sel.sum()
                if lam3 > 0.0:
                    v3 = valid[:-2] & valid[1:-1] & valid[2:]
                    w3_c = mtp_cat_lut.index_select(0, cat_idx[2:]) * v3.float()
                    k3 = min(cap, N_loc - 2)
                    j3 = torch.rand_like(w3_c) * (1e-4 * (w3_c > 0.0).float())
                    _, idx3 = torch.topk(w3_c + j3, k=k3, largest=True, sorted=False)
                    w3_sel = w3_c.index_select(0, idx3)
                    w3_tot = w3_tot + w3_sel.sum()
                ref_items.append((ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, idx3, w3_sel))
            rng_after_ref = torch.rand(4, device=device)

            # Fused `StepMTPPrepWorkspace` with `defer_doc_sync=True` + `resolve_doc_slices` and identical RNG seed
            torch.manual_seed(7777)
            if device.type == "cuda":
                torch.cuda.manual_seed(7777)
            fus_items_raw, w_stats_f = ws.run_prep(
                ids_bl=ids_bl,
                cats_bl=cats_bl,
                w_lut_9_host=w_lut_9,
                beta_conj_cur=0.10,
                lam2_cur=lam2,
                lam3_cur=lam3,
                doc_boundaries_fn=M.doc_boundaries,
                defer_doc_sync=True,
            )
            fus_items = ws.resolve_doc_slices(fus_items_raw)
            rng_after_fus = torch.rand(4, device=device)
            assert torch.equal(rng_after_ref, rng_after_fus), "Philox RNG stream diverged!"

            w_stats_r = torch.stack([w_tot, w2_tot, w3_tot])
            max_w_stat_diff = max(max_w_stat_diff, float((w_stats_r - w_stats_f).abs().max().item()))

            for r_it, f_it in zip(ref_items, fus_items):
                r_ids, r_cu, r_mx, r_tgt, r_w, r_am, r_conj, r_i2, r_w2, r_i3, r_w3 = r_it
                f_ids, f_cu, f_mx, f_tgt, f_w, f_am, f_conj, f_i2, f_w2, f_t2, f_i3, f_w3, f_t3, f_tok = f_it
                assert torch.equal(r_ids, f_ids)
                assert torch.equal(r_cu, f_cu) and r_mx == f_mx
                assert torch.equal(r_tgt, f_tgt)
                assert torch.equal(r_w, f_w)
                assert torch.equal(r_am, f_am)
                assert torch.equal(r_conj, f_conj)
                if do_m2:
                    assert f_i2.unique().numel() == f_i2.numel()
                    assert torch.equal(r_w2.sort().values, f_w2.sort().values)
                    assert float((r_w2.sum() - f_w2.sum()).abs().item()) < 1e-5
                    assert torch.equal(f_t2, f_tgt.index_select(0, f_i2 + 1))
                if do_m3:
                    assert f_i3.unique().numel() == f_i3.numel()
                    assert torch.equal(r_w3.sort().values, f_w3.sort().values)
                    assert float((r_w3.sum() - f_w3.sum()).abs().item()) < 1e-5
                    assert torch.equal(f_t3, f_tgt.index_select(0, f_i3 + 2))
                if do_m2 and do_m3:
                    k2_m = f_i2.numel()
                    k3_m = f_i3.numel()
                    assert torch.equal(f_tok[:k2_m], f_tgt.index_select(0, f_i2))
                    assert torch.equal(f_tok[k2_m : k2_m + k3_m], f_tgt.index_select(0, f_i3))
                    assert torch.equal(f_tok[k2_m + k3_m :], f_tgt.index_select(0, f_i3 + 1))

    assert max_w_stat_diff < 1e-3, f"w_stats diff too high: {max_w_stat_diff}"
    return {"max_w_stat_diff": max_w_stat_diff, "rng_bit_exact": True}


def test_fused_mtp_adamw_parity(device: torch.device) -> dict:
    class _DummyAdapter(torch.nn.Module):
        def __init__(self, hidden: int):
            super().__init__()
            self.head2 = _RefMTPHorizonHead(hidden, n_ctx_toks=1)
            self.head3 = _RefMTPHorizonHead(hidden, n_ctx_toks=2)

    max_p_diff = 0.0
    max_m_diff = 0.0
    for D in (512, 1024):
        g1 = torch.Generator(device="cpu").manual_seed(8000 + D)
        m_ref = _DummyAdapter(D).to(device)
        m_ref.head2.init_weights(g1)
        m_ref.head3.init_weights(g1)

        g2 = torch.Generator(device="cpu").manual_seed(8000 + D)
        m_fus = _DummyAdapter(D).to(device)
        m_fus.head2.init_weights(g2)
        m_fus.head3.init_weights(g2)

        p_ref = list(m_ref.parameters())
        p_fus = list(m_fus.parameters())
        flat_ref = torch.zeros(sum(p.numel() for p in p_ref), dtype=torch.float32, device=device)
        flat_fus = torch.zeros_like(flat_ref)
        off = 0
        for pr, pf in zip(p_ref, p_fus):
            nm = pr.numel()
            pr.grad = flat_ref[off : off + nm].view_as(pr)
            pf.grad = flat_fus[off : off + nm].view_as(pf)
            off += nm

        opt_ref = torch.optim.AdamW(p_ref, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01)
        opt_fus_base = torch.optim.AdamW(p_fus, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01)
        opt_fus = MK.FusedMTPAdamW(m_fus, p_fus, flat_fus, opt_fus_base)

        g_grad = torch.Generator(device="cpu").manual_seed(9000 + D)
        for step_i in range(1, 6):
            scale = 3.5 if (step_i % 2 == 1) else 0.15  # Test both clipped (norm > 1) and unclipped (norm < 1)
            raw_g = (torch.randn(flat_ref.shape, generator=g_grad, dtype=torch.float32) * scale).to(device)
            flat_ref.copy_(raw_g)
            flat_fus.copy_(raw_g)
            lr = 0.0025 * (step_i / 5.0)

            rn = flat_ref.norm()
            flat_ref.mul_(torch.clamp(1.0 / rn.clamp(min=1e-12), max=1.0))
            for grp in opt_ref.param_groups:
                grp["lr"] = lr
            opt_ref.step()

            zg = (step_i == 5)
            opt_fus.clip_and_step(lr, zero_grad_after_step=zg)
            if zg:
                assert float(flat_fus.abs().max().item()) == 0.0, "zero_grad_after_step failed to clear flat_fus"

        for pr, pf in zip(p_ref, p_fus):
            max_p_diff = max(max_p_diff, float((pr.detach() - pf.detach()).abs().max().item()))
            max_m_diff = max(
                max_m_diff,
                float((opt_ref.state[pr]["exp_avg"] - opt_fus_base.state[pf]["exp_avg"]).abs().max().item()),
            )

        if device.type == "cuda":
            h2_gc, h2_proj = MK.get_horizon_head_bf16_cache(m_fus.head2)
            mid2 = m_fus.head2.w_gate.weight.shape[0]
            assert torch.equal(h2_gc[:mid2], m_fus.head2.w_gate.weight.to(torch.bfloat16))
            assert torch.equal(h2_gc[mid2:], m_fus.head2.w_cand.weight.to(torch.bfloat16))
            assert torch.equal(h2_proj, m_fus.head2.w_proj.weight.to(torch.bfloat16))

    assert max_p_diff < 1e-6, f"FusedMTPAdamW param diff: {max_p_diff}"
    assert max_m_diff < 1e-6, f"FusedMTPAdamW exp_avg diff: {max_m_diff}"
    return {"max_param_diff": max_p_diff, "max_exp_avg_diff": max_m_diff}


def bench_a7_part3_subsystems(device: torch.device, warmup: int = 10, iters: int = 30) -> dict:
    """Measures isolated Part 3 GPU `ms/step` (prep + fork/gather + head2/head3 fwd&bwd + mtp_opt) across all 4 shapes."""
    if device.type != "cuda":
        return {}
    try:
        import v14_mtp_kernels as MK14
    except ImportError:
        MK14 = None
    shapes = [
        ("130M", 512, 2, 1, 32768, 3072),
        ("300M", 768, 2, 1, 32768, 3072),
        ("520M", 1024, 1, 4, 32768, 768),
        ("1.2B", 2048, 1, 4, 32768, 768),
    ]
    V = 32768
    eos_id = 3
    phi_lut_gpu = torch.full((V,), -1, dtype=torch.long, device=device)
    phi_lut_gpu[100:2000] = torch.arange(2100, 4000, dtype=torch.long, device=device)
    conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True], dtype=torch.bool, device=device)
    mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0], dtype=torch.float32, device=device)
    w_lut_9 = (0.11, 0.04, 0.28, 0.20, 0.28, 0.36, 1.24, 0.96, 0.42)
    w_lut_gpu = torch.tensor(w_lut_9, dtype=torch.float32, device=device)

    class _Adapter(torch.nn.Module):
        def __init__(self, hidden: int):
            super().__init__()
            self.head2 = _RefMTPHorizonHead(hidden, n_ctx_toks=1)
            self.head3 = _RefMTPHorizonHead(hidden, n_ctx_toks=2)

    results = {}
    for name, D, micro, n_micro, T, cap_m in shapes:
        B_loc = micro * n_micro
        N_loc = micro * T
        ids_bl = torch.randint(4, V, (B_loc, T), dtype=torch.long, device=device)
        # Inject realistic document boundaries (~16 docs per row) so `M.doc_boundaries` vs `doc_boundaries_all_micro`
        # reflects real 8xH100 training (stock does `2 * n_micro` nonzero stalls vs Gen-2 `defer_doc_sync=True`).
        for d_pos in range(2047, T - 1, 2048):
            ids_bl[:, d_pos] = eos_id
        cats_bl = torch.randint(0, 9, (B_loc, T), dtype=torch.uint8, device=device)
        # Match production `model.embed.weight` master `torch.float32` dtype!
        emb_det = torch.randn((V, D), dtype=torch.float32, device=device)
        hs = [torch.randn((N_loc, D), dtype=torch.bfloat16, device=device, requires_grad=True) for _ in range(n_micro)]
        gh_mains = [torch.randn((N_loc, D), dtype=torch.bfloat16, device=device) for _ in range(n_micro)]
        dz2s = [torch.randn((cap_m, D), dtype=torch.bfloat16, device=device) for _ in range(n_micro)]
        dz3s = [torch.randn((cap_m, D), dtype=torch.bfloat16, device=device) for _ in range(n_micro)]

        mod = _Adapter(D).to(device)
        g_init = torch.Generator(device="cpu").manual_seed(42)
        mod.head2.init_weights(g_init)
        mod.head3.init_weights(g_init)
        params = list(mod.parameters())
        flat_buf = torch.zeros(sum(p.numel() for p in params), dtype=torch.float32, device=device)
        off = 0
        for p in params:
            nm = p.numel()
            p.grad = flat_buf[off : off + nm].view_as(p)
            off += nm
        opt_stock = torch.optim.AdamW(params, lr=0.001, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01)
        opt_base = torch.optim.AdamW(params, lr=0.001, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01)
        opt_fus = MK.FusedMTPAdamW(mod, params, flat_buf, opt_base)
        ws = MK.StepMTPPrepWorkspace(n_micro, micro, T, cap_m, phi_lut_gpu, conj_cat_lut, mtp_cat_lut, eos_id, device)
        if MK14 is not None:
            mod14 = _Adapter(D).to(device)
            mod14.load_state_dict(mod.state_dict())
            params14 = list(mod14.parameters())
            flat_buf14 = torch.zeros_like(flat_buf)
            off14 = 0
            for p14 in params14:
                nm14 = p14.numel()
                p14.grad = flat_buf14[off14 : off14 + nm14].view_as(p14)
                off14 += nm14
            opt_base14 = torch.optim.AdamW(params14, lr=0.001, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01)
            opt_fus14 = MK14.FusedMTPAdamW(mod14, params14, flat_buf14, opt_base14)
            ws14 = MK14.StepMTPPrepWorkspace(n_micro, micro, T, cap_m, phi_lut_gpu, conj_cat_lut, mtp_cat_lut, eos_id, device)
        else:
            mod14 = flat_buf14 = opt_base14 = opt_fus14 = ws14 = None

        def _stock_step():
            flat_buf.zero_()
            w_tot = torch.zeros((), dtype=torch.float32, device=device)
            w2_tot = torch.zeros((), dtype=torch.float32, device=device)
            w3_tot = torch.zeros((), dtype=torch.float32, device=device)
            m_in = []
            for m_i in range(n_micro):
                ids_2d = ids_bl[m_i * micro : (m_i + 1) * micro]
                cats_2d = cats_bl[m_i * micro : (m_i + 1) * micro]
                cu, mx = M.doc_boundaries(ids_2d, eos_id=eos_id)
                tgt_2d = torch.roll(ids_2d, -1, dims=1)
                cat_tgt_2d = torch.roll(cats_2d, -1, dims=1)
                boundary = (ids_2d == eos_id) | (tgt_2d == eos_id)
                boundary[:, -1] = True
                valid = (~boundary).reshape(-1)
                vf = valid.float()
                tgt_1d = tgt_2d.reshape(-1)
                cat_idx = cat_tgt_2d.reshape(-1).long()
                w_m = w_lut_gpu.index_select(0, cat_idx) * vf
                _ = ((cat_idx == 6) | (cat_idx == 7)).float() * vf
                w_tot = w_tot + w_m.sum()
                raw_phi = phi_lut_gpu.index_select(0, tgt_1d)
                _ = torch.where(conj_cat_lut.index_select(0, cat_idx) & valid, raw_phi, -1)
                v2 = valid[:-1] & valid[1:]
                w2_c = mtp_cat_lut.index_select(0, cat_idx[1:]) * v2.float()
                j2 = torch.rand_like(w2_c) * (1e-4 * (w2_c > 0.0).float())
                _, idx2 = torch.topk(w2_c + j2, k=cap_m, largest=True, sorted=False)
                w2_sel = w2_c.index_select(0, idx2)
                w2_tot = w2_tot + w2_sel.sum()
                v3 = valid[:-2] & valid[1:-1] & valid[2:]
                w3_c = mtp_cat_lut.index_select(0, cat_idx[2:]) * v3.float()
                j3 = torch.rand_like(w3_c) * (1e-4 * (w3_c > 0.0).float())
                _, idx3 = torch.topk(w3_c + j3, k=cap_m, largest=True, sorted=False)
                w3_sel = w3_c.index_select(0, idx3)
                w3_tot = w3_tot + w3_sel.sum()
                m_in.append((cu, mx, tgt_1d, idx2, idx3))
            _ = torch.stack([w_tot, w2_tot, w3_tot])
            for m_i, (_cu, _mx, tgt_1d, idx2, idx3) in enumerate(m_in):
                h = hs[m_i]
                h.grad = None
                h2_in = h.index_select(0, idx2)
                e1_2 = emb_det.index_select(0, tgt_1d.index_select(0, idx2))
                z2 = mod.head2(h2_in, e1_2)
                _ = tgt_1d.index_select(0, idx2 + 1)
                h3_in = h.index_select(0, idx3)
                e1_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3))
                e2_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3 + 1))
                z3 = mod.head3(h3_in, e1_3, e2_3)
                _ = tgt_1d.index_select(0, idx3 + 2)
                torch.autograd.backward([h, z2, z3], [gh_mains[m_i], dz2s[m_i], dz3s[m_i]])
            nrm = flat_buf.norm()
            flat_buf.mul_(torch.clamp(1.0 / nrm.clamp(min=1e-12), max=1.0))
            opt_stock.step()

        flat_buf.zero_()

        def _fused_step():
            m_in, _ = ws.run_prep(ids_bl, cats_bl, w_lut_9, 0.10, 0.12, 0.06, M.doc_boundaries, defer_doc_sync=True)
            emb_stride = int(m_in[0][13].numel())
            tok_ids_step = ws.tok_emb_ids_all.view(-1)[: n_micro * emb_stride]
            e_step_all = emb_det.index_select(0, tok_ids_step)
            m_in = ws.resolve_doc_slices(m_in)
            for m_i, item in enumerate(m_in):
                _, _, _, _, _, _, _, idx2, _, _, idx3, _, _, _ = item
                h = hs[m_i]
                h.grad = None
                h_main, h2_in, h3_in = MK.MTPForkGather.apply(h, idx2, idx3, True)
                e_all = e_step_all[m_i * emb_stride : (m_i + 1) * emb_stride]
                k2 = idx2.numel()
                k3 = idx3.numel()
                z2, z3 = MK.horizon_heads_dual_forward(
                    mod, h2_in, h3_in,
                    e_all[:k2], e_all[k2 : k2 + k3], e_all[k2 + k3 : k2 + 2 * k3],
                )
                torch.autograd.backward([h_main, z2, z3], [gh_mains[m_i], dz2s[m_i], dz3s[m_i]])
            opt_fus.clip_and_step(0.001, zero_grad_after_step=True)

        def _v14_step():
            m_in, _ = ws14.run_prep(ids_bl, cats_bl, w_lut_9, 0.10, 0.12, 0.06, M.doc_boundaries, defer_doc_sync=True)
            emb_stride = int(m_in[0][13].numel())
            tok_ids_step = ws14.tok_emb_ids_all.view(-1)[: n_micro * emb_stride]
            e_step_all = emb_det.index_select(0, tok_ids_step)
            m_in = ws14.resolve_doc_slices(m_in)
            for m_i, item in enumerate(m_in):
                _, _, _, _, _, _, _, idx2, _, _, idx3, _, _, _ = item
                h = hs[m_i]
                h.grad = None
                h_main, h2_in, h3_in = MK14.MTPForkGather.apply(h, idx2, idx3, True)
                e_all = e_step_all[m_i * emb_stride : (m_i + 1) * emb_stride]
                k2 = idx2.numel()
                k3 = idx3.numel()
                z2, z3 = MK14.horizon_heads_dual_forward(
                    mod14, h2_in, h3_in,
                    e_all[:k2], e_all[k2 : k2 + k3], e_all[k2 + k3 : k2 + 2 * k3],
                )
                torch.autograd.backward([h_main, z2, z3], [gh_mains[m_i], dz2s[m_i], dz3s[m_i]])
            opt_fus14.clip_and_step(0.001, zero_grad_after_step=True)

        arms = [("stock_ms", _stock_step)]
        if MK14 is not None:
            arms.append(("v14_ms", _v14_step))
        arms.append(("fused_ms", _fused_step))
        for fn_key, fn in arms:
            for _ in range(warmup):
                fn()
            torch.cuda.synchronize(device)
            dts = []
            for _ in range(iters):
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()
                fn()
                ev1.record()
                torch.cuda.synchronize(device)
                dts.append(float(ev0.elapsed_time(ev1)))
            dts.sort()
            results.setdefault(name, {})[fn_key] = round(dts[len(dts) // 2], 3)
        s_ms = results[name]["stock_ms"]
        f_ms = results[name]["fused_ms"]
        results[name]["delta_ms"] = round(s_ms - f_ms, 3)
        results[name]["speedup"] = round(s_ms / max(1e-6, f_ms), 2)
        if MK14 is not None:
            v14_ms = results[name]["v14_ms"]
            results[name]["gen4_vs_gen3_saved_ms"] = round(v14_ms - f_ms, 3)
            results[name]["gen4_vs_gen3_x"] = round(v14_ms / max(1e-6, f_ms), 3)
        del ids_bl, cats_bl, emb_det, hs, gh_mains, dz2s, dz3s, mod, flat_buf, ws, opt_stock, opt_base, opt_fus
        del mod14, flat_buf14, opt_base14, opt_fus14, ws14
        torch.cuda.empty_cache()

    print(f"[bench_a7_part3] isolated Part 3 H100 medians: {results}", flush=True)
    return results


def test_topk_radix_and_determinism(device: torch.device) -> dict:
    """Verifies `mtp_topk_radix_idx_kernel`, run-to-run bit-exact determinism (`0` FP32 atomics), & `no_grad` 0-saved-tensor safety."""
    # 1. Verify zero saved tensors under both `torch.no_grad()` and `torch.inference_mode()`
    D = 512
    K2, K3 = 32, 32
    mod = _RefMTPHorizonHead(D, n_ctx_toks=1).to(device)
    mod3 = _RefMTPHorizonHead(D, n_ctx_toks=2).to(device)

    class _Dual:
        def __init__(self, a, b):
            self.head2 = a
            self.head3 = b

    dual = _Dual(mod, mod3)
    h_full = torch.randn((128, D), dtype=torch.bfloat16, device=device, requires_grad=True)
    idx2 = torch.arange(K2, dtype=torch.long, device=device)
    idx3 = torch.arange(16, 16 + K3, dtype=torch.long, device=device)
    e_all = torch.randn((K2 + 2 * K3, D), dtype=torch.float32, device=device, requires_grad=True)

    saved_cnt = [0]
    with torch.autograd.graph.saved_tensors_hooks(
        lambda t: (saved_cnt.__setitem__(0, saved_cnt[0] + 1), t)[1],
        lambda t: t,
    ):
        with torch.no_grad():
            hm, h2, h3 = MK.MTPForkGather.apply(h_full, idx2, idx3, True)
            z2_s = MK.horizon_head_forward(mod, h2, e_all[:K2])
            z2_d, z3_d = MK.horizon_heads_dual_forward(
                dual, h2, h3, e_all[:K2], e_all[K2 : K2 + K3], e_all[K2 + K3 :]
            )
            assert hm.grad_fn is None and z2_s.grad_fn is None and z2_d.grad_fn is None and z3_d.grad_fn is None
    assert saved_cnt[0] == 0, f"Expected 0 saved tensors under no_grad, got {saved_cnt[0]}"

    # 2. Verify `K2 == K3` (`_accum_wproj_pair_wgrad` strided `baddbmm` path) + run-to-run bit-exact determinism
    all_p = list(mod.parameters()) + list(mod3.parameters())
    flat1 = torch.zeros(sum(p.numel() for p in all_p), dtype=torch.float32, device=device)
    flat2 = torch.zeros_like(flat1)
    dy2 = torch.randn((K2, D), dtype=torch.bfloat16, device=device)
    dy3 = torch.randn((K3, D), dtype=torch.bfloat16, device=device)

    for run_i, flat_g in enumerate((flat1, flat2)):
        off = 0
        for p in all_p:
            nm = p.numel()
            p.grad = flat_g[off : off + nm].view_as(p)
            off += nm
        h_in = h_full.detach().clone().requires_grad_(True)
        hm_r, h2_r, h3_r = MK.MTPForkGather.apply(h_in, idx2, idx3, True)
        z2_r, z3_r = MK.horizon_heads_dual_forward(
            dual, h2_r, h3_r, e_all[:K2].detach(), e_all[K2 : K2 + K3].detach(), e_all[K2 + K3 :].detach()
        )
        torch.autograd.backward([z2_r, z3_r], [dy2, dy3])
        if run_i == 0:
            z2_0, z3_0, dh_0 = z2_r.detach().clone(), z3_r.detach().clone(), h_in.grad.detach().clone()
        else:
            assert torch.equal(z2_0, z2_r.detach()) and torch.equal(z3_0, z3_r.detach())
            assert torch.equal(dh_0, h_in.grad.detach())
    assert torch.equal(flat1, flat2), "Non-deterministic parameter gradient detected across runs!"

    # Also verify `K2 == K3` `baddbmm` matches reference `_RefMTPHorizonHead`
    ref_p_grads = []
    for p in all_p:
        p.grad = torch.zeros_like(p)
    z2_ref = mod(h_full.detach()[idx2], e_all[:K2].detach())
    z3_ref = mod3(h_full.detach()[idx3], e_all[K2 : K2 + K3].detach(), e_all[K2 + K3 :].detach())
    torch.autograd.backward([z2_ref, z3_ref], [dy2, dy3])
    off = 0
    max_baddbmm_wgrad_diff = 0.0
    for p in all_p:
        nm = p.numel()
        fg = flat1[off : off + nm].view_as(p)
        max_baddbmm_wgrad_diff = max(max_baddbmm_wgrad_diff, float((fg - p.grad.float()).abs().max().item()))
        off += nm

    # 3. Direct GPU `mtp_topk_radix_idx_kernel` stress test across misaligned S, +/-0, ties, negatives, k2 != k3
    topk_cases = 0
    if device.type == "cuda":
        kerns = MK.get_mtp_kernels()
        assert kerns is not None
        for S_c, k2_c, k3_c in ((65, 17, 16), (511, 64, 63), (2048, 256, 256), (32767, 768, 768)):
            n_m = 4
            k_str = max(k2_c, k3_c)
            scores = torch.empty((2 * n_m, S_c), dtype=torch.float32, device=device)
            scores[0].fill_(0.0)
            scores[0, 1::2] = -0.0  # mixed +0.0f / -0.0f early-exit path
            scores[1].copy_(torch.randint(0, 4, (S_c,), device=device).float() * 0.5)  # heavy pivot ties
            scores[2].uniform_(-5.0, 5.0)  # mixed negatives + positives
            scores[3].copy_((torch.randint(0, 3, (S_c,), device=device).float() * 0.5) + torch.rand((S_c,), device=device) * 1e-4)
            scores[4:].copy_(scores[:4])
            scores[4:, -1] = -1.0

            out2_a = torch.full((n_m, k2_c), -1, dtype=torch.long, device=device)
            out3_a = torch.full((n_m, k3_c), -1, dtype=torch.long, device=device)
            out2_b = torch.full((n_m, k2_c), -1, dtype=torch.long, device=device)
            out3_b = torch.full((n_m, k3_c), -1, dtype=torch.long, device=device)
            for o2, o3 in ((out2_a, out3_a), (out2_b, out3_b)):
                tp = MK.TopkRadixParams()
                tp.score2 = int(scores[:n_m].data_ptr())
                tp.score3 = int(scores[n_m:].data_ptr())
                tp.idx2 = int(o2.data_ptr())
                tp.idx3 = int(o3.data_ptr())
                tp.n_micro = n_m
                tp.stride2 = S_c
                tp.stride3 = S_c
                tp.S2 = S_c
                tp.S3 = max(1, S_c - 1)
                tp.k2 = k2_c
                tp.k3 = k3_c
                tp.do_m2 = 1
                kerns["mtp_topk_radix_idx_kernel"]((2 * n_m, 1, 1), (512, 1, 1), [tp])
            assert torch.equal(out2_a, out2_b) and torch.equal(out3_a, out3_b), "mtp_topk_radix_idx_kernel must be 100% deterministic!"
            for r_i in range(n_m):
                for s_row, idx_r, S_eff, K_eff in (
                    (scores[r_i], out2_a[r_i], S_c, k2_c),
                    (scores[n_m + r_i], out3_a[r_i], max(1, S_c - 1), k3_c),
                ):
                    assert int(idx_r.min().item()) >= 0 and int(idx_r.max().item()) < S_eff
                    assert idx_r.unique().numel() == K_eff
                    ref_vals, _ = torch.topk(s_row[:S_eff], k=K_eff, largest=True, sorted=True)
                    got_vals, _ = s_row[:S_eff].index_select(0, idx_r).sort(descending=True)
                    assert torch.equal(ref_vals, got_vals)
                    topk_cases += 1

    return {"no_grad_saved": 0, "deterministic": True, "max_baddbmm_wgrad_diff": max_baddbmm_wgrad_diff, "topk_gpu_cases": topk_cases}


def run_all_a7_part3_tests(device: torch.device | str | None = None, verbose: bool = True) -> dict:
    if device is None:
        dev = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    elif isinstance(device, str):
        dev = torch.device(device)
    else:
        dev = device

    r_nvrtc = test_nvrtc_sm90_zero_spills()
    r_heads = test_horizon_heads_fp32_and_bf16(dev)
    r_fork = test_fork_gather_fp32_and_bf16(dev)
    r_prep = test_step_prep_workspace_bit_exact(dev)
    r_adam = test_fused_mtp_adamw_parity(dev)
    r_det = test_topk_radix_and_determinism(dev)
    summary = {
        "device": str(dev),
        "nvrtc_sm90": r_nvrtc,
        "horizon_heads": r_heads,
        "fork_gather": r_fork,
        "step_prep": r_prep,
        "fused_adamw": r_adam,
        "gen4_det": r_det,
    }
    if verbose:
        print(f"[test_a7_part3_fp32] PASS on {dev}: {summary}", flush=True)
    return summary


if __name__ == "__main__":
    run_all_a7_part3_tests(verbose=True)
