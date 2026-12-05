"""TRITON_INTERPRET=1 + NaN-poisoned TortureMockFA verification of sr-46 A3 Part B on sr-69 FAR_INPLACE.

Usage:
    TRITON_INTERPRET=1 python3 test_partb_inplace.py /path/to/a3_inplace_partb
"""
from __future__ import annotations

import os
import sys
import torch

os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, sys.argv[1])
import inkling_attn_fused as F  # noqa: E402

torch.manual_seed(0)


class TortureMockFA:
    """Emulates FA3 varlen + seqused, leaving NaNs in all unwritten o/lse/dq/dk/dv rows and strided lse."""

    @staticmethod
    def _flash_attn_forward(q, k, v, kn, vn, qv, out, cu_q, cu_k, cu_kn, sq, sk, mq, mk, *rest, causal, window_size_left, **kw):
        N, H, _ = q.shape
        o = torch.full_like(q, float("nan"))
        lse_pad = torch.full((H, N + 128), float("nan"), dtype=torch.float32, device=q.device)
        for b in range(cu_k.numel() - 1):
            L = int(sq[b])
            a_q, a_k = int(cu_q[b]), int(cu_k[b])
            if L == 0:
                continue
            cu = torch.tensor([0, L], dtype=torch.int32, device=q.device)
            ob, lb = F._far_fwd_torch(q[a_q : a_q + L], k[a_k : a_k + L], v[a_k : a_k + L], cu, L, window_size_left)
            o[a_q : a_q + L] = ob
            lse_pad[:, a_q : a_q + L] = lb
        return o, lse_pad

    @staticmethod
    def _flash_attn_backward(do, q, k, v, out, lse, cu_q, cu_k, sq, sk, mq, mk, dq, dk, dv, scale, causal, wl, *rest):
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
for HD in (64, 128):
    for dtype in (torch.float32, torch.bfloat16):
        for lens in ([40, 3, 16, 17, 60, 5], [100], [10, 12, 15], [16, 33, 2, 2, 80, 16, 1]):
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
            for tag, ip, pb in (("packed", False, False), ("inplace", True, False), ("partb", True, True)):
                F._BOUNDS_CACHE.clear()
                F._BOUNDS_OWNER = (None, None, -1, -1)
                F.InklingAttnFused.FAR_INPLACE = ip
                F.InklingAttnFused.A3_PARTB_FUSED = pb
                F._far_backend = (lambda qf: None) if not ip else (lambda qf: TortureMockFA)
                xt = [t.clone().detach().requires_grad_(True) for t in (q, k, v, r, P, s)]
                o = F.InklingAttnFused.apply(*xt, ds, de, False, 1024, REL, cu if ip else None, max(lens))
                o.backward(go)
                res[tag] = (o.detach(), xt[0].grad, xt[1].grad, xt[2].grad, xt[5].grad)
                with torch.inference_mode():
                    F._BOUNDS_CACHE.clear()
                    F._BOUNDS_OWNER = (None, None, -1, -1)
                    res[tag + "_inf"] = F.inkling_attn_fused(q, k, v, r, P, s, ds, de, False, 1024, REL, cu if ip else None, max(lens))
            tol = 1e-5 if dtype == torch.float32 else 6e-2
            diffs = [float((a.float() - b.float()).abs().max()) for a, b in zip(res["packed"], res["partb"])]
            ip_diffs = [float((a.float() - b.float()).abs().max()) for a, b in zip(res["inplace"], res["partb"])]
            inf_d = float((res["packed_inf"].float() - res["partb_inf"].float()).abs().max())
            nan = any(torch.isnan(t).any().item() for t in res["partb"]) or torch.isnan(res["partb_inf"]).any().item()
            assert max(diffs) <= tol and max(ip_diffs) <= tol and inf_d <= tol and not nan, (
                HD, dtype, lens, diffs, ip_diffs, inf_d, nan
            )
print("ALL_PARTB_TRITON_INTERPRET_OK")
