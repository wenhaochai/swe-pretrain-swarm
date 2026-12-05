"""TRITON_INTERPRET=1 + UniversalTortureMockFA verification of the 3-way A3 Unified Stack (Part A + Part B + Part C).

Verifies all 5 arms (`g1_base`, `part_a`, `part_ab`, `part_ac`, `part_abc`):
  - `single_slice` (`[100]`) with `b1_4d` AND `varlen_b1` + `SINGLE_SLICE=True` `far_merge_inplace` / `far_inplace_grad_add_3`
  - `multi_doc` (`[40, 3, 16, 17, 60, 5]`, `[16, 33, 2, 2, 80, 16, 1]`) with NaN-poisoned unwritten rows & scratch
  - `all_short_docs` (`[10, 12, 15]`) with both `max_seqlen=15 <= REL=16` zero-call early-out AND `max_seqlen=None`
  - `inference_mode()` -> `autograd` on identical `(doc_start, doc_end)` (`_BOUNDS_CACHE` non-inference safety)
  - `HD in (64, 128)`, `dtype in (fp32, bf16)`
  - `full_q_sink_rel_proj` `3-GEMM` vs `1-GEMM` fwd+bwd parity at `H in (8, 12, 16)` (`pad_s in (8, 4, 0)`)
"""
from __future__ import annotations

import os
import sys
import torch

os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, sys.argv[1])
import inkling_attn_fused as F  # noqa: E402
import sr20_full_attn_bwd as SR20  # noqa: E402

torch.manual_seed(0)


class UniversalTortureMockFA:
    """Emulates FA3 4D (`b1_4d`), `varlen_b1` (`sq=None`), and `varlen + seqused` (`sq!=None`), poisoning unwritten rows."""

    calls_fwd = 0
    calls_bwd = 0

    @staticmethod
    def _flash_attn_forward(q, k, v, kn, vn, qv, out, cu_q, cu_k, cu_kn, sq, sk, mq, mk, *rest, causal, window_size_left, **kw):
        UniversalTortureMockFA.calls_fwd += 1
        if q.ndim == 4:
            # 4D fixed-batch B=1 fast path (`b1_4d`)
            assert q.shape[0] == 1 and cu_q is None and cu_k is None
            T, H, _ = q.shape[1], q.shape[2], q.shape[3]
            cu = torch.tensor([0, T], dtype=torch.int32, device=q.device)
            ob, lb = F._far_fwd_torch(q[0], k[0], v[0], cu, T, window_size_left)
            return ob.to(q.dtype).unsqueeze(0), lb.unsqueeze(0)
        N, H, _ = q.shape
        o = torch.full_like(q, float("nan"))
        lse_pad = torch.full((H, N + 64), float("nan"), dtype=torch.float32, device=q.device)
        if sq is None:
            for b in range(cu_k.numel() - 1):
                a_q, b_q = int(cu_q[b]), int(cu_q[b + 1])
                a_k, b_k = int(cu_k[b]), int(cu_k[b + 1])
                L = b_q - a_q
                assert L == (b_k - a_k)
                if L == 0:
                    continue
                cu = torch.tensor([0, L], dtype=torch.int32, device=q.device)
                ob, lb = F._far_fwd_torch(q[a_q:b_q], k[a_k:b_k], v[a_k:b_k], cu, L, window_size_left)
                o[a_q:b_q] = ob.to(q.dtype)
                lse_pad[:, a_q:b_q] = lb
            return o, lse_pad[:, :N]
        for b in range(cu_k.numel() - 1):
            L = int(sq[b])
            a_q, a_k = int(cu_q[b]), int(cu_k[b])
            if L == 0:
                continue
            cu = torch.tensor([0, L], dtype=torch.int32, device=q.device)
            ob, lb = F._far_fwd_torch(q[a_q : a_q + L], k[a_k : a_k + L], v[a_k : a_k + L], cu, L, window_size_left)
            o[a_q : a_q + L] = ob.to(q.dtype)
            lse_pad[:, a_q : a_q + L] = lb
        return o, lse_pad

    @staticmethod
    def _flash_attn_backward(do, q, k, v, out, lse, cu_q, cu_k, sq, sk, mq, mk, dq, dk, dv, scale, causal, wl, *rest):
        UniversalTortureMockFA.calls_bwd += 1
        if q.ndim == 4:
            T = q.shape[1]
            dq.fill_(float("nan"))
            dk.fill_(float("nan"))
            dv.fill_(float("nan"))
            cu = torch.tensor([0, T], dtype=torch.int32, device=q.device)
            g = F._far_bwd_torch(do[0], q[0], k[0], v[0], out[0], lse[0], cu, T, wl)
            dq[0] = g[0].to(dq.dtype)
            dk[0] = g[1].to(dk.dtype)
            dv[0] = g[2].to(dv.dtype)
            return
        if sq is None:
            dq.fill_(float("nan"))
            dk.fill_(float("nan"))
            dv.fill_(float("nan"))
            for b in range(cu_k.numel() - 1):
                a_q, b_q = int(cu_q[b]), int(cu_q[b + 1])
                a_k, b_k = int(cu_k[b]), int(cu_k[b + 1])
                L = b_q - a_q
                if L == 0:
                    continue
                cu = torch.tensor([0, L], dtype=torch.int32, device=q.device)
                g = F._far_bwd_torch(do[a_q:b_q], q[a_q:b_q], k[a_k:b_k], v[a_k:b_k], out[a_q:b_q], lse[:, a_q:b_q], cu, L, wl)
                dq[a_q:b_q] = g[0].to(dq.dtype)
                dk[a_k:b_k] = g[1].to(dk.dtype)
                dv[a_k:b_k] = g[2].to(dv.dtype)
            return
        if F.InklingAttnFused.A3_BWD_EMPTY and F.InklingAttnFused.A3_PARTB_FUSED:
            dq.fill_(float("nan"))
            dk.fill_(float("nan"))
            dv.fill_(float("nan"))
        for b in range(cu_k.numel() - 1):
            L = int(sq[b])
            a_q, a_k = int(cu_q[b]), int(cu_k[b])
            if L == 0:
                continue
            cu = torch.tensor([0, L], dtype=torch.int32, device=q.device)
            g = F._far_bwd_torch(
                do[a_q : a_q + L], q[a_q : a_q + L], k[a_k : a_k + L], v[a_k : a_k + L],
                out[a_q : a_q + L], lse[:, a_q : a_q + L], cu, L, wl,
            )
            dq[a_q : a_q + L] = g[0].to(dq.dtype)
            dk[a_k : a_k + L] = g[1].to(dk.dtype)
            dv[a_k : a_k + L] = g[2].to(dv.dtype)


def _dense_band_fwd(q, k, v, r, P, sinks_f, ds, de, sl, w, rel):
    N, H, HD = q.shape
    rep = H // k.shape[1]
    idx = torch.arange(N, device=q.device)
    dist_m = idx[:, None] - idx[None, :]
    valid = (idx[None, :] >= ds[:, None]) & (idx[None, :] < de[:, None]) & (dist_m >= 0) & (dist_m < w)
    rl = torch.einsum("nhc,tc->hnt", r.float(), P.float())
    lag_c = dist_m.clamp(0, rel - 1)
    outs, lses = [], []
    for h in range(H):
        kvh = h // rep
        sc = (q[:, h].float() @ k[:, kvh].float().t()) * (HD ** -0.5)
        b = rl[h, idx[:, None], lag_c]
        sc = (sc + torch.where(dist_m < rel, b, torch.zeros_like(b))).masked_fill(~valid, float("-inf"))
        sc_all = torch.cat([sinks_f[:, h : h + 1], sc], dim=-1)
        lse_h = torch.logsumexp(sc_all, dim=-1)
        p = torch.exp(sc - lse_h[:, None])
        outs.append((p @ v[:, kvh].float()).to(q.dtype))
        lses.append(lse_h)
    return torch.stack(outs, dim=1), torch.stack(lses, dim=1)


def _dense_band_bwd(do, q, k, v, r, P, lse, delta, ds, de, sl, w, rel):
    N, H, HD = q.shape
    KV = k.shape[1]
    rep = H // KV
    idx = torch.arange(N, device=q.device)
    dist_m = idx[:, None] - idx[None, :]
    valid = (idx[None, :] >= ds[:, None]) & (idx[None, :] < de[:, None]) & (dist_m >= 0) & (dist_m < w)
    rl = torch.einsum("nhc,tc->hnt", r.float(), P.float())
    lag_c = dist_m.clamp(0, rel - 1)
    dq = torch.zeros_like(q, dtype=torch.float32)
    dk = torch.zeros_like(k, dtype=torch.float32)
    dv = torch.zeros_like(v, dtype=torch.float32)
    dr = torch.zeros_like(r, dtype=torch.float32)
    dP = torch.zeros_like(P, dtype=torch.float32)
    scale = HD ** -0.5
    for h in range(H):
        kvh = h // rep
        sc = (q[:, h].float() @ k[:, kvh].float().t()) * scale
        b = rl[h, idx[:, None], lag_c]
        sc = (sc + torch.where(dist_m < rel, b, torch.zeros_like(b))).masked_fill(~valid, float("-inf"))
        p = torch.exp(sc - lse[:, h : h + 1])
        dp = do[:, h].float() @ v[:, kvh].float().t()
        ds_m = p * (dp - delta[:, h : h + 1])
        dq[:, h] = (ds_m * scale) @ k[:, kvh].float()
        dk[:, kvh] += (ds_m.t() * scale) @ q[:, h].float()
        dv[:, kvh] += p.t() @ do[:, h].float()
    return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), dr.to(r.dtype), dP


F._band_fwd, F._band_bwd = _dense_band_fwd, _dense_band_bwd
SR20._FORCE_EXEC_FOR_TEST = True

REL = 16
ARMS = (
    ("g1_base", False, False, False),
    ("part_a", True, False, False),
    ("part_ab", True, True, False),
    ("part_ac", True, False, True),
    ("part_abc", True, True, True),
)

for HD in (64, 128):
    for dtype in (torch.float32, torch.bfloat16):
        for lens in ([40, 3, 16, 17, 60, 5], [100], [10, 12, 15], [16, 33, 2, 2, 80, 16, 1]):
            for mxs_mode in ("tight", "none"):
                mxs = max(lens) if mxs_mode == "tight" else None
                N, H, KV = sum(lens), 4, 2
                cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0)), dtype=torch.int32)
                seg = torch.searchsorted(cu[1:], torch.arange(N, dtype=torch.int32), right=True)
                ds, de = cu[seg], cu[seg + 1]
                q = (torch.randn(N, H, HD) * 0.5).to(dtype)
                k = (torch.randn(N, KV, HD) * 0.5).to(dtype)
                v = torch.randn(N, KV, HD).to(dtype)
                r = (torch.randn(N, H, 16) * 0.3).to(dtype)
                P = torch.randn(REL, 16) * 0.1
                s = torch.randn(N, H).to(dtype)
                go = torch.randn(N, H, HD).to(dtype)

                res = {}
                for tag, ip, pb, pc in ARMS:
                    F._BOUNDS_CACHE.clear()
                    F._BOUNDS_OWNER = (None, None, -1, -1)
                    SR20._BWD_PLAN_CACHE.clear()
                    SR20._FWD_PLAN_CACHE.clear()
                    F.InklingAttnFused.FAR_INPLACE = ip
                    F.InklingAttnFused.A3_PARTB_FUSED = pb
                    F.InklingAttnFused.A3_PARTC_BWD = pc
                    SR20.ENABLE_SR20_A3 = pc
                    F._far_backend = (lambda qf: None) if not ip else (lambda qf: UniversalTortureMockFA)

                    # Run inference_mode FIRST on the SAME (ds, de) to verify _BOUNDS_CACHE never leaks inference tensors!
                    with torch.inference_mode():
                        res[tag + "_inf"] = F.inkling_attn_fused(
                            q, k, v, r, P, s, ds, de, False, 1024, REL, cu if ip else None, mxs
                        )

                    UniversalTortureMockFA.calls_fwd = 0
                    UniversalTortureMockFA.calls_bwd = 0
                    xt = [t.clone().detach().requires_grad_(True) for t in (q, k, v, r, P, s)]
                    o = F.InklingAttnFused.apply(*xt, ds, de, False, 1024, REL, cu if ip else None, mxs)
                    o.backward(go)
                    res[tag] = (o.detach(), xt[0].grad, xt[1].grad, xt[2].grad, xt[5].grad)

                    if ip and (pb or pc) and mxs is not None and mxs <= REL:
                        assert UniversalTortureMockFA.calls_fwd == 0 and UniversalTortureMockFA.calls_bwd == 0

                tol = 1e-5 if dtype == torch.float32 else 6e-2
                for cand in ("part_a", "part_ab", "part_ac", "part_abc"):
                    diffs = [float((a.float() - b.float()).abs().max()) for a, b in zip(res["g1_base"], res[cand])]
                    inf_d = float((res["g1_base_inf"].float() - res[cand + "_inf"].float()).abs().max())
                    nan = any(torch.isnan(t).any().item() for t in res[cand]) or torch.isnan(res[cand + "_inf"]).any().item()
                    assert max(diffs) <= tol and inf_d <= tol and not nan, (
                        cand, HD, dtype, lens, mxs_mode, diffs, inf_d, nan
                    )

# Also verify Part C 16-row-aligned full_q_sink_rel_proj across H in (8, 12, 16) (pad_s in (8, 4, 0)) in fp32 & bf16
for H, hd, D in ((8, 64, 512), (12, 64, 768), (16, 64, 1024), (16, 128, 2048)):
    for dtype in (torch.float32, torch.bfloat16):
        N, d_rel = 37, 16
        q_in0 = torch.randn(N, D, dtype=dtype)
        wq0 = torch.randn(H * hd, D, dtype=torch.float32) * 0.05
        ws0 = torch.randn(H, D, dtype=torch.float32) * 0.05
        wr0 = torch.randn(H * d_rel, D, dtype=torch.float32) * 0.05
        gq = torch.randn(N, H, hd, dtype=dtype)
        gs = torch.randn(N, H, dtype=torch.float32)
        gr = torch.randn(N, H, d_rel, dtype=dtype)
        outs = {}
        for fuse in (False, True):
            SR20.ENABLE_SR20_A3 = True
            SR20.ENABLE_FULL_QSR_FUSE = fuse
            qi = q_in0.clone().detach().requires_grad_(True)
            wq = wq0.clone().detach().requires_grad_(True)
            ws = ws0.clone().detach().requires_grad_(True)
            wr = wr0.clone().detach().requires_grad_(True)
            qr, sk, rr = SR20.full_q_sink_rel_proj(qi, wq, ws, wr, H, hd, d_rel)
            loss = (qr.float() * gq.float()).sum() + (sk * gs).sum() + (rr.float() * gr.float()).sum()
            loss.backward()
            outs[fuse] = (qr.detach(), sk.detach(), rr.detach(), qi.grad, wq.grad, ws.grad, wr.grad)
        if dtype == torch.float32:
            for a, b in zip(outs[False], outs[True]):
                assert float((a.float() - b.float()).abs().max()) <= 1e-5
        else:
            # Forward outputs and weight grads are bitwise identical in bf16; dX (`qi.grad`) fuses 3 bf16 roundings into 1 fp32-accumulated rounding (<= 1 bf16 ULP).
            for idx_o, (a, b) in enumerate(zip(outs[False], outs[True])):
                if idx_o != 3:
                    assert float((a.float() - b.float()).abs().max()) == 0.0
                else:
                    dx_ref = (
                        gq.reshape(N, -1).double() @ wq0.to(dtype).double()
                        + gs.to(dtype).double() @ ws0.to(dtype).double()
                        + gr.reshape(N, -1).double() @ wr0.to(dtype).double()
                    )
                    err_3 = float((a.double() - dx_ref).abs().max())
                    err_1 = float((b.double() - dx_ref).abs().max())
                    ulp = torch.finfo(torch.bfloat16).eps * float(dx_ref.abs().max())
                    assert err_1 <= ulp and float((a.float() - b.float()).abs().max()) <= 2.0 * ulp, (err_1, err_3, ulp)

print("ALL_ABC_UNIFIED_TORTURE_TESTS_OK")
