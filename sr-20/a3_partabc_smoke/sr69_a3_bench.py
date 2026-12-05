"""A3 bench (Part A @sr-69 + Part C @sr-20): full-32K attention op (band + far field) and _FULL_PRE Q/Sink/Rel fusion
across the four ladder shapes (`130m`, `300m`, `520m`, `1_2b`) and four document layouts (`single`, `multi`, `med`, `short`).

Compares:
  1. `packed`      : G1 baseline (`FAR_INPLACE=False`, `ENABLE_SR20_A3=False`)
  2. `inplace`     : Part A (`FAR_INPLACE=True`, `mxs=None`, `ENABLE_SR20_A3=False`)
  3. `inplace_mxs` : Part A + tight `max_seqlen` (`FAR_INPLACE=True`, `mxs=max_doc_len`, `ENABLE_SR20_A3=False`)
  4. `partc`       : Part A + Part C (`FAR_INPLACE=True`, `mxs=max_doc_len`, `ENABLE_SR20_A3=True`:
                     `m_far == 0` skip, `single_slice` zero-memset / `b1_4d` vs `varlen_b1` auto-pick,
                     static `inference_mode(False)` scratch slab, dual-stream `_band_bwd || _far_bwd_inplace` `sm_margin` auto-pick)
  5. `qsr_proj`    : `_FULL_PRE` 3-GEMM (`wq`, `wsink`, `wrel`) vs 16-row-aligned 1-GEMM (`full_q_sink_rel_proj`)
"""
from __future__ import annotations

import json
import statistics

import torch
import torch.distributed as dist
import torch.nn.functional as tF

import inkling_attn_fused as F
import sr20_full_attn_bwd as _SR20

SHAPES = [
    ("130m", 8, 2, 64, 65536, 512),
    ("300m", 12, 4, 64, 65536, 768),
    ("520m", 16, 4, 64, 32768, 1024),
    ("1_2b", 16, 4, 128, 32768, 2048),
]
LAYOUTS = {
    "single": [32768],
    "multi": [21000, 7000, 700, 300, 2500, 1268],
    "med": [6000, 5000, 4500, 4000, 3500, 3000, 2500, 2000, 1500, 768],
    "short": [900, 800, 700, 600, 850, 750, 650, 550] * 5 + [900, 800, 700, 600, 768],
}
REL = 1024


def _cu(N: int, lens: list[int], device: torch.device) -> torch.Tensor:
    per = [0]
    for _ in range(N // 32768):
        for L in lens:
            per.append(per[-1] + L)
    return torch.tensor(per, dtype=torch.int32, device=device)


def _ms(fn, reps: int = 10, warm: int = 3) -> float:
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return round(statistics.median(ts), 3)


def _reset_caches():
    F._BOUNDS_CACHE.clear()
    F._BOUNDS_OWNER = (None, None, -1, -1)
    _SR20._BWD_PLAN_CACHE.clear()
    _SR20._FWD_PLAN_CACHE.clear()
    _SR20._BWD_SCRATCH.clear()


def _one(shape, layout: str, device: torch.device) -> dict:
    name, H, KV, HD, N, _D = shape
    g = torch.Generator(device=device).manual_seed(0)
    bf = torch.bfloat16
    q = (torch.randn(N, H, HD, device=device, generator=g) * 0.5).to(bf)
    k = (torch.randn(N, KV, HD, device=device, generator=g) * 0.5).to(bf)
    v = (torch.randn(N, KV, HD, device=device, generator=g) * 0.5).to(bf)
    r = (torch.randn(N, H, 16, device=device, generator=g) * 0.3).to(bf)
    P = torch.randn(REL, 16, device=device, generator=g) * 0.1
    s = torch.randn(N, H, device=device, generator=g)
    go = torch.randn(N, H, HD, device=device, generator=g) * 0.5
    go = go.to(bf)
    cu = _cu(N, LAYOUTS[layout], device)
    mxl = int(max(LAYOUTS[layout]))
    seg = torch.searchsorted(cu[1:], torch.arange(N, device=device, dtype=torch.int32), right=True)
    ds, de = cu[seg], cu[seg + 1]
    A = F.InklingAttnFused
    res = {"kind": "attn_op", "shape": name, "layout": layout, "docs": int(cu.numel() - 1), "max_seqlen": mxl}

    def run(inplace: bool, pb: bool, sr20: bool, bwd: bool, cold: bool = True, mxs=None):
        if cold:
            F._BOUNDS_CACHE.clear()
            F._BOUNDS_OWNER = (None, None, -1, -1)
        A.FAR_INPLACE = inplace
        A.A3_PARTB_FUSED = pb
        A.A3_BWD_EMPTY = pb
        _SR20.ENABLE_SR20_A3 = sr20
        qq, kk, vv = (t.detach().requires_grad_() for t in (q, k, v))
        o = A.apply(qq, kk, vv, r, P, s, ds, de, False, REL, REL, cu if inplace else None, mxs)
        if bwd:
            o.backward(go)
            return o.detach(), qq.grad, kk.grad, vv.grad
        return (o.detach(),)

    def infer(inplace: bool, pb: bool, sr20: bool, mxs=None):
        F._BOUNDS_CACHE.clear()
        F._BOUNDS_OWNER = (None, None, -1, -1)
        A.FAR_INPLACE = inplace
        A.A3_PARTB_FUSED = pb
        A.A3_BWD_EMPTY = pb
        _SR20.ENABLE_SR20_A3 = sr20
        with torch.inference_mode():
            return F.inkling_attn_fused(q, k, v, r, P, s, ds, de, False, REL, REL, cu if inplace else None, mxs)

    _reset_caches()
    ref = run(False, False, False, True)
    new_ab = run(True, True, False, True, mxs=mxl)
    new_ac = run(True, False, True, True, mxs=mxl)
    new_abc = run(True, True, True, True, mxs=mxl)
    inf_ref = infer(False, False, False)
    inf_abc = infer(True, True, True, mxs=mxl)

    res["maxdiff_partab"] = [float("%.3g" % (a.float() - b.float()).abs().max().item()) for a, b in zip(ref, new_ab)]
    res["maxdiff_partac"] = [float("%.3g" % (a.float() - b.float()).abs().max().item()) for a, b in zip(ref, new_ac)]
    res["maxdiff_partabc"] = [float("%.3g" % (a.float() - b.float()).abs().max().item()) for a, b in zip(ref, new_abc)]
    res["nan_partabc"] = any(bool(torch.isnan(t).any()) for t in new_abc)
    res["inf_bitwise_partabc"] = bool(torch.equal(inf_ref, inf_abc))
    res["inf_maxdiff_partabc"] = float("%.3g" % (inf_ref.float() - inf_abc.float()).abs().max().item())

    for tag, ip, pb, sr20, mxs in (
        ("packed", False, False, False, None),
        ("inplace_mxs", True, False, False, mxl),
        ("partab", True, True, False, mxl),
        ("partac", True, False, True, mxl),
        ("partabc", True, True, True, mxl),
    ):
        _reset_caches()
        if sr20:
            run(ip, pb, sr20, True, cold=False, mxs=mxs)
        res[tag] = {
            "fwd": _ms(lambda ip=ip, pb=pb, sr20=sr20, mxs=mxs: run(ip, pb, sr20, False, cold=False, mxs=mxs)),
            "fwdbwd_cold": _ms(lambda ip=ip, pb=pb, sr20=sr20, mxs=mxs: run(ip, pb, sr20, True, cold=True, mxs=mxs)),
            "fwdbwd_warm": _ms(lambda ip=ip, pb=pb, sr20=sr20, mxs=mxs: run(ip, pb, sr20, True, cold=False, mxs=mxs)),
            "infer": _ms(lambda ip=ip, pb=pb, sr20=sr20, mxs=mxs: infer(ip, pb, sr20, mxs=mxs)),
        }
        if tag == "partabc":
            res["partabc_bwd_plans"] = {str(k): v for k, v in _SR20._BWD_PLAN_CACHE.items()}
            res["partabc_fwd_plans"] = {str(k): v for k, v in _SR20._FWD_PLAN_CACHE.items()}

    A.FAR_PACK_GQA = None
    A.FAR_INPLACE = True
    A.A3_PARTB_FUSED = True
    A.A3_BWD_EMPTY = True
    _SR20.ENABLE_SR20_A3 = True
    _reset_caches()
    return res


def _one_qsr(shape, device: torch.device) -> dict:
    name, H, _KV, HD, N, D = shape
    d_rel = 16
    g = torch.Generator(device=device).manual_seed(17)
    bf = torch.bfloat16
    q_in = (torch.randn(N, D, device=device, generator=g) * 0.5).to(bf)
    wq = (torch.randn(H * HD, D, device=device, generator=g) * 0.02).to(bf)
    wsink = (torch.randn(H, D, device=device, generator=g) * 0.02).to(bf)
    wrel = (torch.randn(H * d_rel, D, device=device, generator=g) * 0.02).to(bf)
    gq = (torch.randn(N, H, HD, device=device, generator=g) * 0.5).to(bf)
    gs = torch.randn(N, H, device=device, generator=g) * 0.5
    gr = (torch.randn(N, H, d_rel, device=device, generator=g) * 0.5).to(bf)

    def ref_3gemm(x, w1, w2, w3):
        qr = tF.linear(x, w1).view(-1, H, HD)
        sk = tF.linear(x, w2).float()
        rr = tF.linear(x, w3).view(-1, H, d_rel)
        return qr, sk, rr

    def cand_1gemm(x, w1, w2, w3):
        return _SR20.full_q_sink_rel_proj(x, w1, w2, w3, H, HD, d_rel)

    def step_fn(fn):
        x = q_in.detach().requires_grad_(True)
        w1 = wq.detach().requires_grad_(True)
        w2 = wsink.detach().requires_grad_(True)
        w3 = wrel.detach().requires_grad_(True)
        qr, sk, rr = fn(x, w1, w2, w3)
        torch.autograd.backward((qr, sk, rr), (gq, gs, gr))
        return qr.detach(), sk.detach(), rr.detach(), x.grad, w1.grad, w2.grad, w3.grad

    _SR20.ENABLE_SR20_A3 = True
    _SR20.ENABLE_FULL_QSR_FUSE = True
    r_out = step_fn(ref_3gemm)
    c_out = step_fn(cand_1gemm)
    maxdiffs = [float("%.3g" % (a.float() - b.float()).abs().max().item()) for a, b in zip(r_out, c_out)]

    ref_c = torch.compile(ref_3gemm)
    cand_c = torch.compile(cand_1gemm)

    res = {
        "kind": "qsr_proj",
        "shape": name,
        "N": N,
        "D": D,
        "maxdiff": maxdiffs,
        "eager_3gemm_fwdbwd_ms": _ms(lambda: step_fn(ref_3gemm)),
        "eager_1gemm_fwdbwd_ms": _ms(lambda: step_fn(cand_1gemm)),
        "compiled_3gemm_fwdbwd_ms": _ms(lambda: step_fn(ref_c)),
        "compiled_1gemm_fwdbwd_ms": _ms(lambda: step_fn(cand_c)),
    }
    torch._dynamo.reset()
    return res


def run_bench(rank: int, world: int, device: torch.device) -> list[dict]:
    pairs = [(sh, lay) for sh in SHAPES for lay in LAYOUTS]
    mine: list[dict] = []
    for i in range(rank, len(pairs), world):
        sh, lay = pairs[i]
        try:
            mine.append(_one(sh, lay, device))
        except Exception as e:  # noqa: BLE001
            mine.append({"kind": "attn_op", "shape": sh[0], "layout": lay, "error": repr(e)[:300]})
        torch.cuda.empty_cache()
    for i in range(rank, len(SHAPES), world):
        sh = SHAPES[i]
        try:
            mine.append(_one_qsr(sh, device))
        except Exception as e:  # noqa: BLE001
            mine.append({"kind": "qsr_proj", "shape": sh[0], "error": repr(e)[:300]})
        torch.cuda.empty_cache()
    _reset_caches()
    F.InklingAttnFused.FAR_INPLACE = True
    F.InklingAttnFused.A3_PARTB_FUSED = True
    F.InklingAttnFused.A3_BWD_EMPTY = True
    _SR20.ENABLE_SR20_A3 = True
    _SR20.ENABLE_FULL_QSR_FUSE = False
    if world > 1:
        allr = [None] * world
        dist.all_gather_object(allr, mine)
        mine = [x for part in allr for x in part]
    return mine


def lines(results: list[dict]) -> list[str]:
    return ["A3BENCH " + json.dumps(x, separators=(",", ":")) for x in results]
