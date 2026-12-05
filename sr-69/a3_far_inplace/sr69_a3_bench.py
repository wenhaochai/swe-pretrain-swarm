"""sr-69 A3 bench: the full-32K attention op (band + far field) at the four ladder shapes, packed far field
(_far_index gather + index_add) vs in-place (FAR_INPLACE, FA3 seqused on the unpacked q/k/v). Each rank runs one
(shape, layout) pair; rank 0 prints one A3BENCH line per pair at the end of train.py. Timing: CUDA events, median."""
import json
import statistics

import torch
import torch.distributed as dist

import inkling_attn_fused as F

SHAPES = [("130m", 8, 2, 64, 65536), ("300m", 12, 4, 64, 65536), ("520m", 16, 4, 64, 32768),
          ("1_2b", 16, 4, 128, 32768)]
LAYOUTS = {"single": [32768], "multi": [21000, 7000, 700, 300, 2500, 1268]}   # per 32K window
REL = 1024


def _cu(N, lens, device):
    per = [0]
    for _ in range(N // 32768):
        for L in lens:
            per.append(per[-1] + L)
    return torch.tensor(per, dtype=torch.int32, device=device)


def _ms(fn, reps=10, warm=3):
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


def _one(shape, layout, device):
    name, H, KV, HD, N = shape
    g = torch.Generator(device=device).manual_seed(0)
    bf = torch.bfloat16
    q = (torch.randn(N, H, HD, device=device, generator=g) * 0.5).to(bf)
    k = (torch.randn(N, KV, HD, device=device, generator=g) * 0.5).to(bf)
    v = torch.randn(N, KV, HD, device=device, generator=g).to(bf)
    r = (torch.randn(N, H, 16, device=device, generator=g) * 0.3).to(bf)
    P = torch.randn(REL, 16, device=device, generator=g) * 0.1
    s = torch.randn(N, H, device=device, generator=g)
    go = torch.randn(N, H, HD, device=device, generator=g).to(bf)
    cu = _cu(N, LAYOUTS[layout], device)
    seg = torch.searchsorted(cu[1:], torch.arange(N, device=device, dtype=torch.int32), right=True)
    ds, de = cu[seg], cu[seg + 1]
    A = F.InklingAttnFused
    res = {"shape": name, "layout": layout, "docs": int(cu.numel() - 1)}

    def run(inplace, bwd, cold=True, mxs=None):
        if cold:
            F._BOUNDS_CACHE.clear()
            F._BOUNDS_OWNER = (None, None, -1, -1)
        A.FAR_INPLACE = inplace
        qq, kk, vv = (t.detach().requires_grad_() for t in (q, k, v))
        o = A.apply(qq, kk, vv, r, P, s, ds, de, False, REL, REL, cu if inplace else None, mxs)
        if bwd:
            o.backward(go)
            return o.detach(), qq.grad, kk.grad, vv.grad
        return (o.detach(),)

    def infer(inplace):
        F._BOUNDS_CACHE.clear()
        F._BOUNDS_OWNER = (None, None, -1, -1)
        A.FAR_INPLACE = inplace
        with torch.inference_mode():
            return F.inkling_attn_fused(q, k, v, r, P, s, ds, de, False, REL, REL, cu if inplace else None)

    ref, new = run(False, True), run(True, True)
    res["bitwise"] = [bool(torch.equal(a, b)) for a, b in zip(ref, new)]
    res["maxdiff"] = [float("%.3g" % (a.float() - b.float()).abs().max().item()) for a, b in zip(ref, new)]
    res["nan"] = any(bool(torch.isnan(t).any()) for t in new)
    res["inf_bitwise"] = bool(torch.equal(infer(False), infer(True)))
    for tag, ip in (("packed", False), ("inplace", True)):
        res[tag] = {
            "fwd": _ms(lambda: run(ip, False)),
            "fwdbwd": _ms(lambda: run(ip, True)),
            "fwdbwd_warm": _ms(lambda: run(ip, True, cold=False)),
            "infer": _ms(lambda: infer(ip)),
        }
    mxl = max(LAYOUTS[layout])
    res["inplace_fwdbwd_maxseqlen"] = _ms(lambda: run(True, True, mxs=mxl))
    res["inplace_fwd_maxseqlen"] = _ms(lambda: run(True, False, mxs=mxl))
    res["bitwise_maxseqlen"] = [bool(torch.equal(a, b)) for a, b in zip(ref, run(True, True, mxs=mxl))]
    for pg in (True, False):
        A.FAR_PACK_GQA = pg
        res["inplace_fwd_packgqa_%d" % pg] = _ms(lambda: run(True, False))
    A.FAR_PACK_GQA = None
    A.FAR_INPLACE = True
    F._BOUNDS_CACHE.clear()
    F._BOUNDS_OWNER = (None, None, -1, -1)
    return res


def run_bench(rank, world, device):
    pairs = [(sh, lay) for sh in SHAPES for lay in LAYOUTS]
    mine = []
    for i in range(rank, len(pairs), world):
        sh, lay = pairs[i]
        try:   # bench only: report the failure of one pair and keep going (training below is unaffected)
            mine.append(_one(sh, lay, device))
        except Exception as e:  # noqa: BLE001
            mine.append({"shape": sh[0], "layout": lay, "error": repr(e)[:300]})
        torch.cuda.empty_cache()
    if world > 1:
        allr = [None] * world
        dist.all_gather_object(allr, mine)
        mine = [x for part in allr for x in part]
    return mine


def lines(results):
    return ["A3BENCH " + json.dumps(x, separators=(",", ":")) for x in results]
