"""Verify in-process ABBA flag toggling (legacy packed vs A3 v3) and 0.0-ULP legacy kernel_set preservation."""
from __future__ import annotations

import os
import sys

os.environ["TRITON_INTERPRET"] = "1"
os.environ["SR20_FORCE_CPU_SLICE"] = "1"

import torch


def load_iaf(tag: str, d: str):
    for k in list(sys.modules):
        if k.startswith(("inkling_attn_fused", "sr20_", "sr46_", "sr53_", "sr72_")):
            sys.modules.pop(k, None)
    sys.path.insert(0, d)
    try:
        import inkling_attn_fused as iaf
        return iaf
    finally:
        sys.path.remove(d)


def _dense_band_fwd(q, k, v, r, P, sinks_f, ds, de, sl, w, rel):
    N, H, HD = q.shape
    rep = H // k.shape[1]
    idx = torch.arange(N)
    dist_m = idx[:, None] - idx[None, :]
    valid = (idx[None, :] >= ds[:, None]) & (idx[None, :] < de[:, None]) & (dist_m >= 0)
    if sl:
        valid = valid & (dist_m < w)
    rl = torch.einsum("nhc,tc->hnt", r.float(), P.float())
    lag_c = dist_m.clamp(0, rel - 1)
    bias = rl[:, idx[:, None], lag_c]
    sc = torch.einsum("qhd,khd->hqk", q.float(), k.float().repeat_interleave(rep, 1)) * (HD ** -0.5) + bias
    sc = sc.masked_fill(~valid[None, :, :], float("-inf"))
    sc_sink = torch.cat([sc, sinks_f.float().transpose(0, 1).unsqueeze(-1)], dim=-1)
    lse = torch.logsumexp(sc_sink, dim=-1).transpose(0, 1).contiguous()
    probs = torch.softmax(sc_sink, dim=-1)[..., :-1]
    out = torch.einsum("hqk,khd->qhd", probs, v.float().repeat_interleave(rep, 1)).to(q.dtype)
    return out, lse


def _dense_band_bwd(do, q, k, v, r, P, lse, delta, ds, de, sl, w, rel):
    with torch.enable_grad():
        N, H, HD = q.shape
        rep = H // k.shape[1]
        idx = torch.arange(N)
        dist_m = idx[:, None] - idx[None, :]
        valid = (idx[None, :] >= ds[:, None]) & (idx[None, :] < de[:, None]) & (dist_m >= 0)
        if sl:
            valid = valid & (dist_m < w)
        qd = q.detach().float().requires_grad_(True)
        kd = k.detach().float().requires_grad_(True)
        vd = v.detach().float().requires_grad_(True)
        rd = r.detach().float().requires_grad_(True)
        Pd = P.detach().float().requires_grad_(True)
        rl = torch.einsum("nhc,tc->hnt", rd, Pd)
        bias = rl[:, idx[:, None], dist_m.clamp(0, rel - 1)]
        sc = torch.einsum("qhd,khd->hqk", qd, kd.repeat_interleave(rep, 1)) * (HD ** -0.5) + bias
        sc = sc.masked_fill(~valid[None, :, :], float("-inf"))
        probs = torch.exp(sc - lse.float().transpose(0, 1).unsqueeze(-1))
        dp = torch.einsum("qhd,khd->hqk", do.float(), vd.repeat_interleave(rep, 1))
        ds_mat = probs * (dp - delta.float().transpose(0, 1).unsqueeze(-1))
        ((probs.detach() * dp).sum() + (ds_mat.detach() * sc).sum()).backward()
        return qd.grad.to(q.dtype), kd.grad.to(k.dtype), vd.grad.to(v.dtype), rd.grad.to(r.dtype), Pd.grad.float()


def run_case(iaf_ref, iaf_v3, DenseMockFA3, N: int, cu: torch.Tensor, ds: torch.Tensor, de: torch.Tensor, mx: int, dtype=torch.bfloat16) -> None:
    torch.manual_seed(7 + N)
    H, KV, HD, DR, REL = 4, 2, 128, 16, 16
    q0 = torch.randn(N, H, HD, dtype=dtype)
    k0 = torch.randn(N, KV, HD, dtype=dtype)
    v0 = torch.randn(N, KV, HD, dtype=dtype)
    r0 = torch.randn(N, H, DR, dtype=dtype)
    P0 = torch.randn(REL, DR, dtype=torch.float32) * 0.2
    s0 = torch.randn(N, H, dtype=torch.float32)
    do0 = torch.randn(N, H, HD, dtype=dtype)

    qr, kr, vr, rr, Pr, sr = [t.clone().requires_grad_(True) for t in (q0, k0, v0, r0, P0, s0)]
    out_ref = iaf_ref.inkling_attn_fused(qr, kr, vr, rr, Pr, sr, ds, de, False, N, REL)
    (out_ref.float() * do0.float()).sum().backward()
    out_ref = out_ref.detach().clone()
    grads_ref = [t.grad.detach().clone() for t in (qr, kr, vr, rr, Pr, sr)]

    def run_v3(enable_a3: bool):
        iaf_v3.InklingAttnFused.FAR_INPLACE = enable_a3
        iaf_v3.InklingAttnFused.A3_PARTB_FUSED = enable_a3
        iaf_v3.InklingAttnFused.A3_BWD_EMPTY = enable_a3
        iaf_v3.InklingAttnFused.A3_PARTC_BWD = enable_a3
        qt, kt, vt, rt, Pt, st = [t.clone().requires_grad_(True) for t in (q0, k0, v0, r0, P0, s0)]
        out = iaf_v3.inkling_attn_fused(qt, kt, vt, rt, Pt, st, ds, de, False, N, REL, cu, mx)
        (out.float() * do0.float()).sum().backward()
        return out.detach().clone(), [t.grad.detach().clone() for t in (qt, kt, vt, rt, Pt, st)]

    out_A1, g_A1 = run_v3(False)
    out_B1, g_B1 = run_v3(True)
    out_B2, g_B2 = run_v3(True)
    out_A2, g_A2 = run_v3(False)

    # Legacy arms A1 and A2 must be 0.0-ULP bit-exact to v1_130m even when passing cu & max_seqlen!
    for arm_name, out_a, g_a in [("A1", out_A1, g_A1), ("A2_post_B", out_A2, g_A2)]:
        assert float((out_a - out_ref).abs().max()) == 0.0, f"N={N} {arm_name} out != ref"
        for i, (ga, gr) in enumerate(zip(g_a, grads_ref)):
            assert float((ga - gr).abs().max()) == 0.0, f"N={N} {arm_name} grad[{i}] != ref"

    # B1 and B2 must be 0.0-ULP bit-exact to each other (deterministic state across toggles)
    assert float((out_B1 - out_B2).abs().max()) == 0.0, f"N={N} B1 != B2 out"
    for gb1, gb2 in zip(g_B1, g_B2):
        assert float((gb1 - gb2).abs().max()) == 0.0, f"N={N} B1 != B2 grad"

    # B1 vs ref: exact math within 1 bf16 ULP (~8e-3) from Triton exp2 vs torch.exp in far_merge_slice_inplace
    out_diff = float((out_B1.float() - out_ref.float()).abs().max())
    g_diffs = [float((gb.float() - gr.float()).abs().max()) for gb, gr in zip(g_B1, grads_ref)]
    max_g_diff = max(g_diffs)
    out_tol = 1e-5 if dtype == torch.float32 else 2e-2
    g_tol = 5e-5 if dtype == torch.float32 else 1.5e-1
    assert out_diff <= out_tol and max_g_diff <= g_tol, f"N={N} dtype={dtype} B1 vs ref out={out_diff:.3e} g_diffs={g_diffs}"
    print(f"  [OK] N={N} mx={mx} {str(dtype).split('.')[-1]}: A1==ref==0.0, A2_post_B==ref==0.0, B1==B2==0.0, B1 vs ref out={out_diff:.3e} grad={max_g_diff:.3e}")


def main() -> None:
    # 1. Baseline v1_130m reference
    iaf_ref = load_iaf("ref", "/opt/start/mainline/v1_130m")
    iaf_ref._band_fwd = _dense_band_fwd
    iaf_ref._band_bwd = _dense_band_bwd

    # 2. a3_v3_prod toggled A (legacy off) -> B (A3 v3 on) -> B (A3 v3 on) -> A (legacy off) on IDENTICAL ds/de/cu!
    iaf_v3 = load_iaf("v3", "/workspace/a3_v3_prod")
    iaf_v3._band_fwd = _dense_band_fwd
    iaf_v3._band_bwd = _dense_band_bwd
    iaf_v3._SR20._FORCE_EXEC_FOR_TEST = True

    class TortureMockFA:
        @staticmethod
        def _flash_attn_forward(q, k, v, kn, vn, qv, out, cu_q, cu_k, cu_kn, sq, sk, mq, mk, *rest, causal=True, window_size_left=-1, **kw):
            if q.ndim == 4:
                T = q.shape[1]
                cu0 = torch.tensor([0, T], dtype=torch.int32, device=q.device)
                ob, lb = iaf_ref._far_fwd_torch(q[0], k[0], v[0], cu0, T, window_size_left)
                return ob.to(q.dtype).unsqueeze(0), lb.unsqueeze(0)
            N_tok, H_tok, _ = q.shape
            o = torch.full_like(q, float("nan"))
            lse_pad = torch.full((H_tok, N_tok + 64), float("nan"), dtype=torch.float32, device=q.device)
            if sq is None:
                for b in range(cu_k.numel() - 1):
                    a_q, b_q = int(cu_q[b]), int(cu_q[b + 1])
                    a_k, b_k = int(cu_k[b]), int(cu_k[b + 1])
                    L = b_q - a_q
                    if L == 0:
                        continue
                    cu0 = torch.tensor([0, L], dtype=torch.int32, device=q.device)
                    ob, lb = iaf_ref._far_fwd_torch(q[a_q:b_q], k[a_k:b_k], v[a_k:b_k], cu0, L, window_size_left)
                    o[a_q:b_q] = ob.to(q.dtype)
                    lse_pad[:, a_q:b_q] = lb
                return o, lse_pad[:, :N_tok]
            for b in range(cu_k.numel() - 1):
                L = int(sq[b])
                a_q, a_k = int(cu_q[b]), int(cu_k[b])
                if L == 0:
                    continue
                cu0 = torch.tensor([0, L], dtype=torch.int32, device=q.device)
                ob, lb = iaf_ref._far_fwd_torch(q[a_q : a_q + L], k[a_k : a_k + L], v[a_k : a_k + L], cu0, L, window_size_left)
                o[a_q : a_q + L] = ob.to(q.dtype)
                lse_pad[:, a_q : a_q + L] = lb
            return o, lse_pad

        @staticmethod
        def _flash_attn_backward(do, q, k, v, out, lse, cu_q, cu_k, sq, sk, mq, mk, dq, dk, dv, scale, causal, wl, *rest):
            if q.ndim == 4:
                T = q.shape[1]
                dq.fill_(float("nan")); dk.fill_(float("nan")); dv.fill_(float("nan"))
                cu0 = torch.tensor([0, T], dtype=torch.int32, device=q.device)
                g = iaf_ref._far_bwd_torch(do[0], q[0], k[0], v[0], out[0], lse[0], cu0, T, wl)
                dq[0] = g[0].to(dq.dtype); dk[0] = g[1].to(dk.dtype); dv[0] = g[2].to(dv.dtype)
                return
            if sq is None:
                dq.fill_(float("nan")); dk.fill_(float("nan")); dv.fill_(float("nan"))
                for b in range(cu_k.numel() - 1):
                    a_q, b_q = int(cu_q[b]), int(cu_q[b + 1])
                    a_k, b_k = int(cu_k[b]), int(cu_k[b + 1])
                    L = b_q - a_q
                    if L == 0:
                        continue
                    cu0 = torch.tensor([0, L], dtype=torch.int32, device=q.device)
                    g = iaf_ref._far_bwd_torch(do[a_q:b_q], q[a_q:b_q], k[a_k:b_k], v[a_k:b_k], out[a_q:b_q], lse[:, a_q:b_q], cu0, L, wl)
                    dq[a_q:b_q] = g[0].to(dq.dtype); dk[a_k:b_k] = g[1].to(dk.dtype); dv[a_k:b_k] = g[2].to(dv.dtype)
                return
            dq.fill_(float("nan")); dk.fill_(float("nan")); dv.fill_(float("nan"))
            for b in range(cu_k.numel() - 1):
                L = int(sq[b])
                a_q, a_k = int(cu_q[b]), int(cu_k[b])
                if L == 0:
                    continue
                cu0 = torch.tensor([0, L], dtype=torch.int32, device=q.device)
                g = iaf_ref._far_bwd_torch(
                    do[a_q : a_q + L], q[a_q : a_q + L], k[a_k : a_k + L], v[a_k : a_k + L],
                    out[a_q : a_q + L], lse[:, a_q : a_q + L], cu0, L, wl,
                )
                dq[a_q : a_q + L] = g[0].to(dq.dtype)
                dk[a_k : a_k + L] = g[1].to(dk.dtype)
                dv[a_k : a_k + L] = g[2].to(dv.dtype)

    iaf_ref._far_backend = lambda qf: TortureMockFA
    iaf_v3._far_backend = lambda qf: TortureMockFA

    for dt in (torch.float32, torch.bfloat16):
        # Case 1: T_far == 0 (all docs <= rel_ext=16, short-circuit desc is None path)
        run_case(
            iaf_ref, iaf_v3, TortureMockFA,
            N=32,
            cu=torch.tensor([0, 16, 32], dtype=torch.int32),
            ds=torch.tensor([0] * 16 + [16] * 16, dtype=torch.int32),
            de=torch.tensor([16] * 16 + [32] * 16, dtype=torch.int32),
            mx=16, dtype=dt,
        )
        # Case 2: T_far > 0 multi-doc (doc0=12 <= 16, doc1=84 > 16)
        run_case(
            iaf_ref, iaf_v3, TortureMockFA,
            N=96,
            cu=torch.tensor([0, 12, 96], dtype=torch.int32),
            ds=torch.tensor([0] * 12 + [12] * 84, dtype=torch.int32),
            de=torch.tensor([12] * 12 + [96] * 84, dtype=torch.int32),
            mx=84, dtype=dt,
        )
        # Case 3: T_far > 0 single-doc (N=96, mx=96 -> single_slice=True b1_4d bwd path!)
        run_case(
            iaf_ref, iaf_v3, TortureMockFA,
            N=96,
            cu=torch.tensor([0, 96], dtype=torch.int32),
            ds=torch.zeros(96, dtype=torch.int32),
            de=torch.full((96,), 96, dtype=torch.int32),
            mx=96, dtype=dt,
        )
    print("[PASS] ABBA in-process toggle (A1 -> B1 -> B2 -> A2_post_B): 0.0-ULP bit-exact legacy preservation & A3 v3 parity!")


if __name__ == "__main__":
    main()
