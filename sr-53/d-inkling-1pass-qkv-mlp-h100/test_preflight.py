"""Offline Hopper SM90 (`sm_90`) cubin register/spill gate + `TRITON_INTERPRET=1` fwd/bwd/MuonH parity suite."""
from __future__ import annotations

import copy
import os
import re
import subprocess
import sys
import tempfile

if os.environ.get("RUN_SM90_SUB") != "1":
    os.environ["TRITON_INTERPRET"] = "1"

import torch
import torch.nn.functional as F
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.runtime.jit import MockTensor, mangle_type

HERE = os.path.dirname(os.path.abspath(__file__))
JOB = os.path.join(HERE, "job")
sys.path.insert(0, JOB)

import model as M  # noqa: E402
import inkling_ckpt  # noqa: E402
import inkling_mlp_fused as MLP  # noqa: E402
import inkling_qkv_fused as QKV  # noqa: E402

CUOBJDUMP = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin", "cuobjdump")
TARGET = GPUTarget("cuda", 90, 32)


def build_sig(fn, args, const):
    sig = {}
    for name, a in zip(fn.arg_names, args):
        if name in const:
            sig[name] = "constexpr"
        elif isinstance(a, torch.dtype):
            sig[name] = mangle_type(MockTensor(a))
        else:
            sig[name] = mangle_type(a)
    return sig


def compile_sm90(fn, args, const, nw=4, ns=2):
    # Temporarily bypass interpret wrapper to access raw JITFunction
    src = ASTSource(fn, build_sig(fn, args, const), constexprs=const)
    k = triton.compile(src, target=TARGET, options={"num_warps": nw, "num_stages": ns})
    with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
        f.write(k.asm["cubin"])
        f.flush()
        out = subprocess.run([CUOBJDUMP, "-res-usage", f.name], capture_output=True, text=True, check=True).stdout
    m = re.search(r"REG:(\d+)\s+STACK:(\d+)", out)
    assert m is not None, f"Failed to parse cuobjdump:\n{out}"
    regs, stack = int(m.group(1)), int(m.group(2))
    spills = getattr(k, "n_spills", 0) or 0
    return dict(regs=regs, stack=stack, spills=spills, shared=k.metadata.shared)


def run_sm90_gate():
    print("=== [1/3] Offline Hopper SM90 (`sm_90`) Cubin Register & Spill Gate ===", flush=True)
    bf16, fp32, i32 = torch.bfloat16, torch.float32, torch.int32
    specs = []
    for D, I, H, KV, hd, dr in [(512, 1408, 6, 2, 64, 16), (1024, 2560, 16, 4, 64, 16)]:
        bd = triton.next_power_of_2(D)
        nw_d = 4 if bd <= 1024 else 8
        specs.extend([
            (f"rms_fwd_D{D}", MLP._rms_norm_fwd_kernel, (fp32, fp32, bf16, fp32, D, D, 32768, D, 1e-6, bd), dict(BLOCK_D=bd), nw_d, 1),
            (f"rms_bwd_D{D}", MLP._rms_norm_bwd_kernel, (bf16, fp32, fp32, fp32, fp32, fp32, D, D, D, D, 32768, D, 1.0 / D, bd), dict(BLOCK_D=bd), nw_d, 1),
            (f"swiglu_fwd_I{I}", MLP._softcap_swiglu_fwd_kernel, (bf16, bf16, 2 * I, I, 32768, I, 4.0, 0.25, 25.0, 0.04, 128), dict(BLOCK_I=128), 4, 2),
            (f"swiglu_bwd_I{I}", MLP._softcap_swiglu_bwd_kernel, (bf16, bf16, bf16, I, 2 * I, 32768, I, 4.0, 0.25, 25.0, 0.04, 128), dict(BLOCK_I=128), 4, 2),
            (f"sconv4_res_fwd_D{D}", MLP._sconv4_res_fwd_kernel, (bf16, fp32, i32, fp32, fp32, fp32, fp32, bf16, D, 1, 1, 1, D, D, 32768, D, 0.4472, True, True, 16, 64), dict(USE_DOC_START=True, HAS_RESIDUAL=True, BLOCK_N=16, BLOCK_C=64), 4, 2),
            (f"sconv4_bwd_D{D}", MLP._sconv4_bwd_kernel, (bf16, bf16, fp32, i32, i32, fp32, fp32, fp32, bf16, fp32, D, D, 1, 1, 1, D, 4 * D, 32768, D, 0.4472, True, 16, 64), dict(USE_DOC_START=True, BLOCK_N=16, BLOCK_C=64), 4, 2),
            (f"unw_rms_fwd_D{D}", QKV._unweighted_rms_norm_fwd_kernel, (bf16, bf16, fp32, D, D, 32768, D, 1e-6, bd), dict(BLOCK_D=bd), nw_d, 1),
            (f"unw_rms_bwd_D{D}", QKV._unweighted_rms_norm_bwd_kernel, (bf16, bf16, fp32, bf16, D, D, D, 32768, D, 1.0 / D, bd), dict(BLOCK_D=bd), nw_d, 1),
            (f"qrs_fwd_H{H}", QKV._q_rel_sink_fwd_kernel, (bf16, fp32, bf16, fp32, bf16, fp32, bf16, bf16, fp32, 2832, 2832, 2832, H * hd, hd, H * dr, dr, H, 32768, H, hd, dr, 8.0, 16.0, True, 16, 64, 16, 16), dict(HAS_LOG_SCALE=True, BLOCK_N=16, BLOCK_HD=64, BLOCK_DR=16, BLOCK_H=16), 4, 2),
            (f"qrs_bwd_H{H}", QKV._q_rel_sink_bwd_kernel, (bf16, bf16, fp32, bf16, fp32, bf16, fp32, fp32, bf16, bf16, bf16, fp32, fp32, H * hd, hd, H * dr, dr, H, 2832, 2832, 2832, 2832, 2832, H * hd, H * dr, 32768, H, hd, dr, 8.0, 16.0, True, 16, 64, 16, 16), dict(HAS_LOG_SCALE=True, BLOCK_N=16, BLOCK_HD=64, BLOCK_DR=16, BLOCK_H=16), 4, 2),
            (f"kv_static_fwd_KV{KV}", QKV._kv_static_sconv_clip_norm_fwd_kernel, (bf16, bf16, fp32, fp32, i32, bf16, bf16, 2832, 2832, KV * hd, hd, KV * hd, hd, 32768, KV, hd, 0.4472, 8.0, 1e-6, 1.0 / hd, 16, 64), dict(BLOCK_N=16, BLOCK_HD=64), 4, 2),
            (f"kv_static_bwd_KV{KV}", QKV._kv_static_recomp_bwd_kernel, (bf16, bf16, bf16, bf16, fp32, fp32, i32, bf16, bf16, KV * hd, hd, KV * hd, hd, 2832, 2832, 2 * KV * hd, 2 * KV * hd, 32768, KV, hd, 0.4472, 8.0, 1e-6, 1.0 / hd, 16, 64), dict(BLOCK_N=16, BLOCK_HD=64), 4, 2),
            (f"kv_dyn_fwd_k_KV{KV}", QKV._kv_dyn_sconv_clip_norm_fwd_kernel, (bf16, bf16, fp32, i32, bf16, 288, 288, KV * hd, hd, 32768, KV, hd, 1.0 / 3.0, 8.0, 1e-6, 1.0 / hd, False, 16, 64), dict(IS_V=False, BLOCK_N=16, BLOCK_HD=64), 4, 2),
            (f"kv_dyn_fwd_v_KV{KV}", QKV._kv_dyn_sconv_clip_norm_fwd_kernel, (bf16, bf16, fp32, i32, bf16, 288, 288, KV * hd, hd, 32768, KV, hd, 1.0 / 3.0, 8.0, 1e-6, 1.0 / hd, True, 16, 64), dict(IS_V=True, BLOCK_N=16, BLOCK_HD=64), 4, 2),
            (f"kv_dyn_recomp_KV{KV}", QKV._kv_dyn_recomp_bwd_kernel, (bf16, bf16, bf16, fp32, i32, fp32, bf16, KV * hd, hd, 288, 288, KV * hd, 288, 32768, KV, hd, 1.0 / 3.0, 8.0, 1e-6, 1.0 / hd, False, 16, 64), dict(IS_V=False, BLOCK_N=16, BLOCK_HD=64), 4, 2),
            (f"kv_dyn_dxdw_KV{KV}", QKV._kv_dyn_sconv_dx_dw_bwd_kernel, (fp32, bf16, bf16, fp32, i32, i32, bf16, fp32, KV * hd, 288, 288, 288, 4 * KV * hd, 32768, KV, hd, 16, 64), dict(BLOCK_N=16, BLOCK_HD=64), 4, 2),
            (f"gate_mul_fwd_H{H}", QKV._sigmoid_gate_mul_fwd_kernel, (bf16, bf16, bf16, H * hd, 2832, H * hd, 32768, H * hd, 128), dict(BLOCK_C=128), 4, 2),
            (f"gate_mul_bwd_H{H}", QKV._sigmoid_gate_mul_bwd_kernel, (bf16, bf16, bf16, bf16, bf16, H * hd, H * hd, 2832, H * hd, H * hd, 32768, H * hd, 128), dict(BLOCK_C=128), 4, 2),
        ])

    max_regs = 0
    for name, fn, args, const, nw, ns in specs:
        res = compile_sm90(fn, args, const, nw=nw, ns=ns)
        max_regs = max(max_regs, res["regs"])
        assert res["spills"] == 0 and res["stack"] == 0, f"SPILL FAIL {name}: {res}"
        print(f"  [PASS sm_90] {name:24s} regs={res['regs']:3d} stack={res['stack']} spills={res['spills']} smem={res['shared']}B", flush=True)
    print(f"  ALL {len(specs)}/{len(specs)} SM90 CUBINS ZERO-SPILL (max_regs={max_regs})\n", flush=True)


def max_rel(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-6) -> float:
    af, bf = a.detach().float(), b.detach().float()
    return float(((af - bf).abs().amax() / bf.abs().amax().clamp(min=eps)).item())


def bf16_max_ulp(a: torch.Tensor, b: torch.Tensor) -> int:
    ia = a.detach().to(torch.bfloat16).view(torch.int16).to(torch.int32)
    ib = b.detach().to(torch.bfloat16).view(torch.int16).to(torch.int32)
    ia = torch.where(ia < 0, -0x8000 - ia, ia)
    ib = torch.where(ib < 0, -0x8000 - ib, ib)
    return int((ia - ib).abs().amax().item())


def fix_interpreter_bf16_casts():
    # Triton 3.6's NumPy interpreter truncates f32 -> bf16 in cast_impl;
    # CUDA uses RTNE. Probe an above-midpoint value and both tie directions
    # before repairing just the interpreter primitive, not the kernel/reference.
    import numpy as np
    import triton.language as tl
    from triton.runtime.interpreter import TensorHandle, interpreter_builder as builder

    probe = np.array([1.006, 1.00390625, 1.01171875], dtype=np.float32)

    def bf16_bits(data):
        return torch.from_numpy(data).bfloat16().view(torch.uint16).numpy()

    original = builder.cast_impl
    if np.array_equal(original(TensorHandle(probe, tl.float32), tl.bfloat16).data, bf16_bits(probe)):
        return

    def cast(src, dst):
        if src.dtype.scalar == tl.float32 and dst.scalar == tl.bfloat16:
            return TensorHandle(bf16_bits(src.data), dst.scalar)
        return original(src, dst)

    builder.cast_impl = cast


def run_interp_parity():
    fix_interpreter_bf16_casts()
    print("=== [2/3] TRITON_INTERPRET=1 End-to-End 1-Pass & 3-Pass Forward/Backward Parity ===", flush=True)
    stock_block, stock_mlp = M.Block.forward, M._MLP_POST
    for n_passes, use_ckpt in [(1, False), (3, True)]:
        cfg = dict(
            M.CONFIG,
            vocab=256,
            hidden=64,
            inter=160,
            layers=6,
            heads=4,
            kv_heads=2,
            head_dim=16,
            d_rel=16,
            rel_extent=32,
            sliding_window_size=16,
            n_layers_per_attn_res_block=3,
            loop_start=3,
            loop_end=6,
            loop_num_passes=n_passes,
            loop_gate_rank=8,
            checkpoint_loop=use_ckpt,
        )
        # Ensure clean stock M first
        M.Block.forward = stock_block
        M._MLP_POST = M._mlp_and_sconv = stock_mlp
        M.grad_ckpt = torch.utils.checkpoint.checkpoint

        torch.manual_seed(1234 + n_passes)
        m_ref = M.Inkling2Mini(cfg)
        m_ref.init_weights(77)
        # Amplify weights & sconv/gate params so L2 clip, softcap, sconv, and message gates are all strongly active!
        with torch.no_grad():
            for n, p in m_ref.named_parameters():
                if "sconv" in n or "query" in n or "msg_gate" in n:
                    p.normal_(0.0, 0.35)
                elif p.ndim == 2:
                    p.mul_(2.5)

        m_f = copy.deepcopy(m_ref)

        ids = torch.randint(0, 256, (32,), dtype=torch.long)
        cu = torch.tensor([0, 1, 3, 7, 19, 32], dtype=torch.int32)
        dy = torch.randn(32, 64, dtype=torch.bfloat16)

        # Stock reference forward + backward
        h_ref = m_ref.hidden(ids, cu, 32)
        (h_ref.float() * dy.float()).sum().backward()

        # Patch QKV + MLP (+ split ckpt when use_ckpt)
        if use_ckpt:
            inkling_ckpt.patch(M)
            MLP.patch(M, patch_block=True, ckpt_mod=inkling_ckpt)
            QKV.patch(M, ckpt_mod=inkling_ckpt)
        else:
            MLP.patch(M, patch_block=True)
            QKV.patch(M)

        h_f = m_f.hidden(ids, cu, 32)
        (h_f.float() * dy.float()).sum().backward()

        fwd_rel = max_rel(h_f, h_ref)
        fwd_ulp = bf16_max_ulp(h_f, h_ref)
        worst_g_rel = 0.0
        worst_g_name = ""
        for (n, pr), (_, pf) in zip(m_ref.named_parameters(), m_f.named_parameters()):
            if pr.grad is None:
                assert pf.grad is None, f"Unexpected grad on {n}"
                continue
            assert pf.grad is not None, f"Missing grad on {n}"
            gr = max_rel(pf.grad, pr.grad)
            if gr > worst_g_rel:
                worst_g_rel, worst_g_name = gr, n
        print(
            f"  [PASS {n_passes}-pass ckpt={use_ckpt}] fwd_rel={fwd_rel:.3e} fwd_max_ulp={fwd_ulp} "
            f"worst_grad_rel={worst_g_rel:.3e} ({worst_g_name})",
            flush=True,
        )
        assert fwd_rel < 2e-2 and fwd_ulp <= 2, f"Forward mismatch: rel={fwd_rel}, ulp={fwd_ulp}"
        assert worst_g_rel < 3e-2, f"Backward mismatch on {worst_g_name}: {worst_g_rel}"


def run_fp32_op_exact():
    print("\n=== [3/3] TRITON_INTERPRET=1 FP32 Exact Analytical Gradient Check ===", flush=True)
    torch.manual_seed(99)
    N, D, I, H, KV, hd, dr = 24, 64, 128, 4, 2, 16, 16
    cu = torch.tensor([0, 2, 5, 13, 24], dtype=torch.int32)
    doc_start, doc_end, log_scale, same1, same2, same3 = M.build_doc_meta(cu, N, 16.0, 0.5)

    # 1. Exact FP32 MLP check
    m_in = torch.randn(N, D, dtype=torch.float32, requires_grad=True)
    res = torch.randn(N, D, dtype=torch.float32, requires_grad=True)
    ln_w = torch.randn(D, dtype=torch.float32, requires_grad=True)
    wg = (torch.randn(I, D, dtype=torch.float32) * 0.5).detach().requires_grad_(True)
    wu = (torch.randn(I, D, dtype=torch.float32) * 2.0).detach().requires_grad_(True)
    wd = (torch.randn(D, I, dtype=torch.float32) * 0.3).detach().requires_grad_(True)
    pm_w = (torch.randn(4, 1, D, dtype=torch.float32) * 0.4).detach().requires_grad_(True)
    dy = torch.randn(N, D, dtype=torch.float32)

    # Reference FP32
    ts_ref = [t.detach().clone().requires_grad_(True) for t in (m_in, res, ln_w, wg, wu, wd, pm_w)]
    y_ref = MLP._ref_mlp_and_sconv(ts_ref[0], ts_ref[1], ts_ref[2], ts_ref[3], ts_ref[4], ts_ref[5], ts_ref[6], same1, same2, same3, 4.0, 25.0, 1e-6, torch.float32)
    (y_ref * dy).sum().backward()

    y_tri = MLP.fused_mlp_sconv_add_res(m_in, res, ln_w, wg, wu, wd, pm_w, doc_start, doc_end, same1, same2, same3, 4.0, 25.0, 1e-6, torch.float32)
    mlp_inputs = (m_in, res, ln_w, wg, wu, wd, pm_w)
    first_grads = torch.autograd.grad(y_tri, mlp_inputs, dy, retain_graph=True)
    (y_tri * dy).sum().backward()
    for t, first in zip(mlp_inputs, first_grads):
        torch.testing.assert_close(t.grad, first, rtol=0, atol=0)

    mlp_f_rel = max_rel(y_tri, y_ref)
    mlp_g_rel = max(max_rel(a.grad, b.grad) for a, b in zip((m_in, res, ln_w, wg, wu, wd, pm_w), ts_ref))
    print(f"  [PASS FP32 MLP+SConv+Res] fwd_rel={mlp_f_rel:.3e} max_grad_rel={mlp_g_rel:.3e}", flush=True)
    assert mlp_f_rel < 2e-6 and mlp_g_rel < 5e-6

    # 2. Exact FP32 SlidingPre6 + AttnPost check
    h_in = torch.randn(N, D, dtype=torch.float32, requires_grad=True)
    iln = torch.randn(D, dtype=torch.float32, requires_grad=True)
    wq = (torch.randn(H * hd, D) * 1.5).requires_grad_(True)
    qs = torch.ones(H * hd, requires_grad=True)
    wk = (torch.randn(KV * hd, D) * 1.5).requires_grad_(True)
    ksw = (torch.randn(4, 1, KV * hd) * 0.4).requires_grad_(True)
    wv = (torch.randn(KV * hd, D) * 1.5).requires_grad_(True)
    vsw = (torch.randn(4, 1, KV * hd) * 0.4).requires_grad_(True)
    wog = (torch.randn(H * hd, D) * 0.8).requires_grad_(True)
    wrel = (torch.randn(H * dr, D) * 2.0).requires_grad_(True)
    rs = torch.ones(H * dr, requires_grad=True)
    wsink = (torch.randn(H, D) * 0.5).requires_grad_(True)
    wo = (torch.randn(D, H * hd) * 0.4).requires_grad_(True)
    pasw = (torch.randn(4, 1, D) * 0.4).requires_grad_(True)
    ao = torch.randn(N, H, hd, requires_grad=True)

    all_t = (h_in, iln, wq, qs, wk, ksw, wv, vsw, wog, wrel, rs, wsink, wo, pasw, ao)
    ref_t = [t.detach().clone().requires_grad_(True) for t in all_t]
    (rh, riln, rwq, rqs, rwk, rksw, rwv, rvsw, rwog, rwrel, rrs, rwsink, rwo, rpasw, rao) = ref_t

    qin_r = M.rms_norm_f32(rh, riln, 1e-6)
    rq = M.scaled_l2_clip(torch.mm(qin_r, rwq.t()).view(N, H, hd), rqs.view(H, hd), 2.0)
    rk = M.l2_clip(M.static_sconv(torch.mm(qin_r, rwk.t()), rksw, same1, same2, same3).view(N, KV, hd), 2.0)
    rv = M.unweighted_rms_norm_f32(M.static_sconv(torch.mm(qin_r, rwv.t()), rvsw, same1, same2, same3).view(N, KV, hd), 1e-6)
    rsinks = torch.mm(qin_r, rwsink.t())
    rrel = M.scaled_l2_clip(torch.mm(qin_r, rwrel.t()).view(N, H, dr), rrs.view(H, dr), 2.0)
    rgated = rao.reshape(N, -1) * torch.sigmoid(torch.mm(qin_r, rwog.t()))
    ra = M.static_sconv(torch.mm(rgated, rwo.t()), rpasw, same1, same2, same3)
    rres = rh + ra
    loss_r = rq.sum() * 0.3 + rk.sum() * 0.5 + rv.sum() * 0.7 + rrel.sum() * 0.2 + rsinks.sum() * 0.1 + (rres * dy).sum()
    loss_r.backward()

    tq, tk, tv, trel, tsinks, tgate = QKV._SlidingPre6FusedFn.apply(
        h_in, iln, wq, qs, wk, ksw, wv, vsw, wog, wrel, rs, wsink, doc_start, doc_end, H, KV, hd, dr, 2.0, 2.0, 1e-6, torch.float32
    )
    tres, _ = QKV._AttnPostFusedFn.apply(ao, tgate, wo, pasw, h_in, doc_start, doc_end, False, 1e-6)
    loss_t = tq.sum() * 0.3 + tk.sum() * 0.5 + tv.sum() * 0.7 + trel.sum() * 0.2 + tsinks.sum() * 0.1 + (tres * dy).sum()
    loss_t.backward()

    qkv_f_rel = max(max_rel(tq, rq), max_rel(tk, rk), max_rel(tv, rv), max_rel(trel, rrel), max_rel(tsinks, rsinks), max_rel(tres, rres))
    qkv_g_rel = max(max_rel(a.grad, b.grad) for a, b in zip(all_t, ref_t))
    print(f"  [PASS FP32 SlidingPre6+AttnPost] fwd_rel={qkv_f_rel:.3e} max_grad_rel={qkv_g_rel:.3e}", flush=True)
    assert qkv_f_rel < 2e-6 and qkv_g_rel < 5e-6

    # 3. Exact FP32 FullDynSingle check (K & V)
    kh = torch.randn(N, D, dtype=torch.float32, requires_grad=True)
    kln = torch.randn(D, dtype=torch.float32, requires_grad=True)
    kstw = (torch.randn(4, 1, KV * hd) * 0.4).requires_grad_(True)
    kwp = (torch.randn(KV * 4, D) * 0.5).requires_grad_(True)
    wk2 = (torch.randn(KV * hd, D) * 1.5).requires_grad_(True)
    dk_up = torch.randn(N, KV, hd, dtype=torch.float32)

    for is_v in (False, True):
        ft = [t.detach().clone().requires_grad_(True) for t in (kh, kln, wk2, kstw, kwp)]
        rt = [t.detach().clone().requires_grad_(True) for t in (kh, kln, wk2, kstw, kwp)]
        kin_r = M.rms_norm_f32(rt[0], rt[1], 1e-6)
        # FP32 ref dynamic_sconv
        dyn_w = torch.mm(kin_r, rt[4].t()).view(N, KV, 1, 4)
        st_w = rt[3].squeeze(1).T.view(1, KV, hd, 4)
        w = (st_w + dyn_w).permute(3, 0, 1, 2).reshape(4, N, KV * hd)
        xr = torch.mm(kin_r, rt[2].t())
        y = xr * w[0] + F.pad(xr[:-1] * same1, (0, 0, 1, 0)) * w[1] + F.pad(xr[:-2] * same2, (0, 0, 2, 0)) * w[2] + F.pad(xr[:-3] * same3, (0, 0, 3, 0)) * w[3]
        conv_r = ((y + xr) * (1.0 / 3.0)).view(N, KV, hd)
        out_r = M.unweighted_rms_norm_f32(conv_r, 1e-6) if is_v else M.l2_clip(conv_r, 2.0)
        (out_r * dk_up).sum().backward()

        out_t = QKV._FullDynSingleFusedFn.apply(ft[0], ft[1], ft[2], ft[3], ft[4], doc_start, doc_end, KV, hd, 2.0, 1e-6, is_v, torch.float32)
        (out_t * dk_up).sum().backward()
        fr = max_rel(out_t, out_r)
        gr = max(max_rel(a.grad, b.grad) for a, b in zip(ft, rt))
        print(f"  [PASS FP32 FullDyn is_v={str(is_v):5s}] fwd_rel={fr:.3e} max_grad_rel={gr:.3e}", flush=True)
        assert fr < 2e-6 and gr < 5e-6


if __name__ == "__main__":
    # Run SM90 gate in a clean subprocess without TRITON_INTERPRET=1 so triton.compile sees JITFunction directly
    if os.environ.get("RUN_SM90_SUB") == "1":
        run_sm90_gate()
        sys.exit(0)
    env_no_interp = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    env_no_interp["RUN_SM90_SUB"] = "1"
    subprocess.run([sys.executable, __file__], env=env_no_interp, check=True)
    run_interp_parity()
    run_fp32_op_exact()
    print("\nALL PREFLIGHT SM90 + INTERP + FP32 GATES PASSED!", flush=True)
