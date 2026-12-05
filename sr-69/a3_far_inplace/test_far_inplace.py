"""CPU check of the in-place far field (FAR_INPLACE) against the packed _far_index path, FA3 mocked by a dense
varlen + seqused emulation that leaves NaN in rows it does not write. Band kernels stubbed (same for both paths)."""
import sys, types, torch
sys.path.insert(0, sys.argv[1])
import inkling_attn_fused as F

torch.manual_seed(0)


class MockFA:
    @staticmethod
    def _flash_attn_forward(q, k, v, kn, vn, qv, out, cu_q, cu_k, cu_kn, sq, sk, mq, mk, *rest, causal, window_size_left,
                            **kw):
        N, H, HD = q.shape
        o = torch.full_like(q, float("nan"))
        lse = torch.full((H, N), float("nan"))
        for b in range(cu_k.numel() - 1):
            L = int(sq[b]); a_q, a_k = int(cu_q[b]), int(cu_k[b])
            if L == 0:
                continue
            cu = torch.tensor([0, L], dtype=torch.int32)
            ob, lb = F._far_fwd_torch(q[a_q:a_q + L], k[a_k:a_k + L], v[a_k:a_k + L], cu, L, window_size_left)
            o[a_q:a_q + L] = ob; lse[:, a_q:a_q + L] = lb
        return o, lse

    @staticmethod
    def _flash_attn_backward(do, q, k, v, out, lse, cu_q, cu_k, sq, sk, mq, mk, dq, dk, dv, scale, causal, wl, *rest):
        for b in range(cu_k.numel() - 1):
            L = int(sq[b]); a_q, a_k = int(cu_q[b]), int(cu_k[b])
            if L == 0:
                continue
            cu = torch.tensor([0, L], dtype=torch.int32)
            g = F._far_bwd_torch(do[a_q:a_q + L], q[a_q:a_q + L], k[a_k:a_k + L], v[a_k:a_k + L], out[a_q:a_q + L],
                                 lse[:, a_q:a_q + L], cu, L, wl)
            dq[a_q:a_q + L] = g[0].to(dq.dtype); dk[a_k:a_k + L] = g[1].to(dk.dtype); dv[a_k:a_k + L] = g[2].to(dv.dtype)


def band_fwd(q, k, v, r, P, sinks_f, ds, de, sl, w, rel):
    g = torch.Generator().manual_seed(1)
    return torch.randn(q.shape, generator=g).to(q.dtype), torch.randn(q.shape[:2], generator=g) * 2


def band_bwd(do, q, k, v, r, P, lse, delta, ds, de, sl, w, rel):
    return (torch.zeros_like(q), torch.zeros_like(k), torch.zeros_like(v), torch.zeros_like(r), torch.zeros_like(P))


F._band_fwd, F._band_bwd = band_fwd, band_bwd
REL = 16
for lens in ([40, 3, 16, 17, 60, 5], [100], [10, 12, 15], [16, 33, 2, 2, 80, 16, 1]):
    N, H, KV, HD = sum(lens), 4, 2, 64
    cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0)), dtype=torch.int32)
    seg = torch.searchsorted(cu[1:], torch.arange(N, dtype=torch.int32), right=True)
    ds, de = cu[seg], cu[seg + 1]
    q = torch.randn(N, H, HD, dtype=torch.float64); k = torch.randn(N, KV, HD, dtype=torch.float64)
    v = torch.randn(N, KV, HD, dtype=torch.float64)
    r = torch.randn(N, H, 16, dtype=torch.float64); P = torch.randn(REL, 16); s = torch.randn(N, H)
    res = {}
    for mode in ("packed", "inplace"):
        F._BOUNDS_CACHE.clear(); F._BOUNDS_OWNER = (None, None, -1, -1)
        F._far_backend = (lambda qf: None) if mode == "packed" else (lambda qf: MockFA)
        qq, kk, vv = (t.clone().requires_grad_() for t in (q, k, v))
        o = F.InklingAttnFused.apply(qq, kk, vv, r, P, s, ds, de, False, 1024, REL, cu)
        go = torch.randn(o.shape, generator=torch.Generator().manual_seed(2), dtype=o.dtype)
        o.backward(go)
        res[mode] = (o.detach(), qq.grad, kk.grad, vv.grad)
        with torch.inference_mode():
            F._BOUNDS_CACHE.clear(); F._BOUNDS_OWNER = (None, None, -1, -1)
            oi = F.inkling_attn_fused(q, k, v, r, P, s, ds.clone(), de.clone(), False, 1024, REL, cu)
        res[mode + "_inf"] = oi
    d = [float((a - b).abs().max()) for a, b in zip(res["packed"], res["inplace"])]
    di = float((res["packed_inf"] - res["inplace_inf"]).abs().max())
    nan = any(torch.isnan(t).any().item() for t in res["inplace"]) or torch.isnan(res["inplace_inf"]).any().item()
    print(lens, "max|diff| out,dq,dk,dv:", ["%.1e" % x for x in d], "inference: %.1e" % di, "nan:", nan)
    assert max(d) < 1e-9 and di < 1e-9 and not nan
print("OK")
