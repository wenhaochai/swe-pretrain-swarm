"""TRITON_INTERPRET=1 + TortureMockFA verification of /workspace/a3_partabc_200 (Part A + Part B + Part C)."""
from __future__ import annotations

import os
import sys

os.environ["TRITON_INTERPRET"] = "1"
sys.path.insert(0, sys.argv[1])

import torch  # noqa: E402
import inkling_attn_fused as F  # noqa: E402
import sr20_full_attn_bwd as SR20  # noqa: E402

torch.manual_seed(0)


class TortureMockFA:
    calls_fwd = 0
    calls_bwd = 0

    @staticmethod
    def _flash_attn_forward(q, k, v, kn, vn, qv, out, cu_q, cu_k, cu_kn, sq, sk, mq, mk, *rest, causal, window_size_left, **kw):
        TortureMockFA.calls_fwd += 1
        if q.ndim == 4:
            assert q.shape[0] == 1 and cu_q is None and cu_k is None
            T = q.shape[1]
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
        TortureMockFA.calls_bwd += 1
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

REL = 16
ARMS = (
    ("g1_base", False, False, False, False, False),
    ("part_a", True, False, False, False, False),
    ("part_ab", True, True, False, False, False),
    ("part_ac", True, False, True, False, False),
    ("part_abc", True, True, True, False, False),
    ("part_abc_static", True, True, True, True, False),
    ("part_abc_fp32add", True, True, True, False, True),
)

checked = 0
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
                for tag, ip, pb, pc, st_p, fp32_add in ARMS:
                    F._BOUNDS_CACHE.clear()
                    F._BOUNDS_OWNER = (None, None, -1, -1)
                    SR20._BWD_PLAN_CACHE.clear()
                    SR20._FWD_PLAN_CACHE.clear()
                    SR20._BWD_SCRATCH.clear()
                    F.InklingAttnFused.FAR_INPLACE = ip
                    F.InklingAttnFused.A3_PARTB_FUSED = pb
                    F.InklingAttnFused.A3_BWD_EMPTY = pb
                    F.InklingAttnFused.A3_PARTC_BWD = pc
                    F.InklingAttnFused.FAR_ADD_FP32 = fp32_add
                    SR20.ENABLE_SR20_A3 = pc
                    SR20.STATIC_HOPPER_PLAN = st_p
                    SR20._FORCE_EXEC_FOR_TEST = True
                    F._far_backend = (lambda qf: None) if not ip else (lambda qf: TortureMockFA)

                    with torch.inference_mode():
                        res[tag + "_inf"] = F.inkling_attn_fused(
                            q, k, v, r, P, s, ds, de, False, 1024, REL, cu if ip else None, mxs
                        )

                    TortureMockFA.calls_fwd = 0
                    TortureMockFA.calls_bwd = 0
                    xt = [t.clone().detach().requires_grad_(True) for t in (q, k, v, r, P, s)]
                    o = F.InklingAttnFused.apply(*xt, ds, de, False, 1024, REL, cu if ip else None, mxs)
                    o.backward(go)
                    res[tag] = (o.detach(), xt[0].grad, xt[1].grad, xt[2].grad, xt[5].grad)

                    if ip and (pb or pc) and mxs is not None and mxs <= REL:
                        assert TortureMockFA.calls_fwd == 0 and TortureMockFA.calls_bwd == 0
                    checked += 1

                tol = 1e-5 if dtype == torch.float32 else 6e-2
                for cand in ("part_a", "part_ab", "part_ac", "part_abc", "part_abc_static", "part_abc_fp32add"):
                    diffs = [float((a.float() - b.float()).abs().max()) for a, b in zip(res["g1_base"], res[cand])]
                    inf_d = float((res["g1_base_inf"].float() - res[cand + "_inf"].float()).abs().max())
                    nan = any(torch.isnan(t).any().item() for t in res[cand]) or torch.isnan(res[cand + "_inf"]).any().item()
                    assert max(diffs) <= tol and inf_d <= tol and not nan, (
                        cand, HD, dtype, lens, mxs_mode, diffs, inf_d, nan
                    )

print(f"ALL_ABC_TORTURE_OK ({checked} checks)")
