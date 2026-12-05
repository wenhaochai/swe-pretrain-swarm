"""A3 Unified v2 bench (Part A @sr-69 + Part B v1/v2 @sr-46 + Part C @sr-20) across the four ladder shapes
(`130m`, `300m`, `520m`, `1_2b`) and four document layouts (`single`, `multi`, `med`, `short`).

Compares:
  1. `packed`      : G1 baseline (`FAR_INPLACE=False`, `A3_PARTB_FUSED=False`, `ENABLE_SR20_A3=False`)
  2. `inplace_mxs` : Part A + tight `max_seqlen` (`FAR_INPLACE=True`, `mxs=max_doc_len`)
  3. `partab_v1`   : Part A + Part B v1 (`USE_V2=False`, `ENABLE_SR20_A3=False`)
  4. `partab_v2`   : Part A + Part B v2 (`USE_V2=True`, `ENABLE_SR20_A3=False`)
  5. `partabc_v1`  : Unified Part A + Part B v1 + Part C (`USE_V2=False`, `ENABLE_SR20_A3=True`)
  6. `partabc_v2`  : Unified Part A + Part B v2 + Part C (`USE_V2=True`, `ENABLE_SR20_A3=True`)
  7. `bwd_prep`    : Sliding/full backward prep (`3-op unfused` vs `Part B v1` vs `Part B v2 BH={4,8}`)
"""
from __future__ import annotations

import json
import statistics

import torch
import torch.distributed as dist

import inkling_attn_fused as F
import sr20_full_attn_bwd as _SR20
import sr46_a3_inplace_fusions as _SR46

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
    go = (torch.randn(N, H, HD, device=device, generator=g) * 0.5).to(bf)
    cu = _cu(N, LAYOUTS[layout], device)
    mxl = int(max(LAYOUTS[layout]))
    seg = torch.searchsorted(cu[1:], torch.arange(N, device=device, dtype=torch.int32), right=True)
    ds, de = cu[seg], cu[seg + 1]
    A = F.InklingAttnFused
    res = {"kind": "attn_op", "shape": name, "layout": layout, "docs": int(cu.numel() - 1), "max_seqlen": mxl}

    def run(inplace: bool, pb: bool, sr20: bool, v2: bool, bwd: bool, cold: bool = True, mxs=None):
        if cold:
            F._BOUNDS_CACHE.clear()
            F._BOUNDS_OWNER = (None, None, -1, -1)
        A.FAR_INPLACE = inplace
        A.A3_PARTB_FUSED = pb
        A.A3_BWD_EMPTY = pb
        _SR20.ENABLE_SR20_A3 = sr20
        _SR46.USE_V2 = v2
        qq, kk, vv = (t.detach().requires_grad_() for t in (q, k, v))
        o = A.apply(qq, kk, vv, r, P, s, ds, de, False, REL, REL, cu if inplace else None, mxs)
        if bwd:
            o.backward(go)
            return o.detach(), qq.grad, kk.grad, vv.grad
        return (o.detach(),)

    def infer(inplace: bool, pb: bool, sr20: bool, v2: bool, mxs=None):
        F._BOUNDS_CACHE.clear()
        F._BOUNDS_OWNER = (None, None, -1, -1)
        A.FAR_INPLACE = inplace
        A.A3_PARTB_FUSED = pb
        A.A3_BWD_EMPTY = pb
        _SR20.ENABLE_SR20_A3 = sr20
        _SR46.USE_V2 = v2
        with torch.inference_mode():
            return F.inkling_attn_fused(q, k, v, r, P, s, ds, de, False, REL, REL, cu if inplace else None, mxs)

    _reset_caches()
    ref = run(False, False, False, False, True)
    new_abc_v1 = run(True, True, True, False, True, mxs=mxl)
    new_abc_v2 = run(True, True, True, True, True, mxs=mxl)
    inf_ref = infer(False, False, False, False)
    inf_abc_v2 = infer(True, True, True, True, mxs=mxl)

    res["maxdiff_partabc_v1"] = [float("%.3g" % (a.float() - b.float()).abs().max().item()) for a, b in zip(ref, new_abc_v1)]
    res["maxdiff_partabc_v2"] = [float("%.3g" % (a.float() - b.float()).abs().max().item()) for a, b in zip(ref, new_abc_v2)]
    res["maxdiff_v2_vs_v1"] = [float("%.3g" % (a.float() - b.float()).abs().max().item()) for a, b in zip(new_abc_v1, new_abc_v2)]
    res["v2_vs_v1_bitwise"] = all(bool(torch.equal(a, b)) for a, b in zip(new_abc_v1, new_abc_v2))
    res["nan_partabc_v2"] = any(bool(torch.isnan(t).any()) for t in new_abc_v2)
    res["inf_bitwise_partabc_v2"] = bool(torch.equal(inf_ref, inf_abc_v2))
    res["inf_maxdiff_partabc_v2"] = float("%.3g" % (inf_ref.float() - inf_abc_v2.float()).abs().max().item())

    for tag, ip, pb, sr20, v2, mxs in (
        ("packed", False, False, False, False, None),
        ("inplace_mxs", True, False, False, False, mxl),
        ("partab_v1", True, True, False, False, mxl),
        ("partab_v2", True, True, False, True, mxl),
        ("partabc_v1", True, True, True, False, mxl),
        ("partabc_v2", True, True, True, True, mxl),
    ):
        _reset_caches()
        if sr20:
            run(ip, pb, sr20, v2, True, cold=False, mxs=mxs)
        res[tag] = {
            "fwd": _ms(lambda ip=ip, pb=pb, sr20=sr20, v2=v2, mxs=mxs: run(ip, pb, sr20, v2, False, cold=False, mxs=mxs)),
            "fwdbwd_cold": _ms(lambda ip=ip, pb=pb, sr20=sr20, v2=v2, mxs=mxs: run(ip, pb, sr20, v2, True, cold=True, mxs=mxs)),
            "fwdbwd_warm": _ms(lambda ip=ip, pb=pb, sr20=sr20, v2=v2, mxs=mxs: run(ip, pb, sr20, v2, True, cold=False, mxs=mxs)),
            "infer": _ms(lambda ip=ip, pb=pb, sr20=sr20, v2=v2, mxs=mxs: infer(ip, pb, sr20, v2, mxs=mxs)),
        }
        if tag == "partabc_v2":
            res["partabc_v2_bwd_plans"] = [list(v) for v in _SR20._BWD_PLAN_CACHE.values()]
            res["partabc_v2_fwd_plans"] = [list(v) for v in _SR20._FWD_PLAN_CACHE.values()]

    A.FAR_PACK_GQA = None
    A.FAR_INPLACE = True
    A.A3_PARTB_FUSED = True
    A.A3_BWD_EMPTY = True
    _SR20.ENABLE_SR20_A3 = True
    _SR46.USE_V2 = True
    _reset_caches()
    return res


def _one_bwd_prep(shape, device: torch.device) -> dict:
    name, H, _KV, HD, N, _D = shape
    g = torch.Generator(device=device).manual_seed(23)
    bf = torch.bfloat16
    dout = (torch.randn(N, H, HD, device=device, generator=g) * 0.5).to(bf)
    out = (torch.randn(N, H, HD, device=device, generator=g) * 0.5).to(bf)
    sinks_f = torch.randn(N, H, device=device, generator=g)
    lse = torch.randn(N, H, device=device, generator=g).abs() + 2.0

    def unfused():
        do = dout.to(bf).contiguous()
        delta = (do.float() * out.float()).sum(-1).contiguous()
        dsinks = (-torch.exp(sinks_f - lse) * delta).to(torch.float32)
        return do, delta, dsinks

    def fused(v2: bool):
        _SR46.USE_V2 = v2
        return _SR46.bwd_prep_do_delta_dsinks(dout, out, sinks_f, lse, bf, torch.float32)

    r0 = unfused()
    r1 = fused(False)
    r2 = fused(True)
    _SR46.USE_V2 = True
    return {
        "kind": "bwd_prep",
        "shape": name,
        "N": N,
        "H": H,
        "HD": HD,
        "v2_vs_v1_bitwise": all(bool(torch.equal(a, b)) for a, b in zip(r1, r2)),
        "maxdiff_v2_vs_unfused": [float("%.3g" % (a.float() - b.float()).abs().max().item()) for a, b in zip(r0, r2)],
        "unfused_ms": _ms(unfused, reps=25, warm=5),
        "v1_ms": _ms(lambda: fused(False), reps=25, warm=5),
        "v2_ms": _ms(lambda: fused(True), reps=25, warm=5),
    }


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
            mine.append(_one_bwd_prep(sh, device))
        except Exception as e:  # noqa: BLE001
            mine.append({"kind": "bwd_prep", "shape": sh[0], "error": repr(e)[:300]})
    _reset_caches()
    F.InklingAttnFused.FAR_INPLACE = True
    F.InklingAttnFused.A3_PARTB_FUSED = True
    F.InklingAttnFused.A3_BWD_EMPTY = True
    _SR20.ENABLE_SR20_A3 = True
    _SR20.ENABLE_FULL_QSR_FUSE = False
    _SR46.USE_V2 = True
    if world > 1:
        allr = [None] * world
        dist.all_gather_object(allr, mine)
        mine = [x for part in allr for x in part]
    return mine


def lines(results: list[dict]) -> list[str]:
    return ["A3BENCH " + json.dumps(x, separators=(",", ":")) for x in results]
