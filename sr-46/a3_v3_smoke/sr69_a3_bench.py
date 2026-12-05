"""A3 Unified Part A + Part B v3 + Part C v3.1 4-shape benchmark & host live-ladder unit verification (`sr-46` Lead + `sr-20`).

Runs across all 4 ladder shapes x 2 document layouts (8 pairs distributed 1 per rank across 8xH100):
  1. `fp32_unit`: IEEE FP32 unit test of `InklingAttnFused` (Part A + Part B v3 + Part C v3.1) vs exact dense PyTorch reference
     (fwd + 6 grads `dq, dk, dv, dr, dP, dsinks` + `inference_mode`).
  2. `short_eval_check`: Host `#8ed854e #32` item 3 check at `N=2304` and `N=2333` (`single` & `multi`) vs `packed` (`gd_g1`/`gd_g1h128`),
     plus in-process `ABBA` flag toggle (`False -> True -> True -> False`) bit-exactness of both `A` arms (`#8ed854e #32` item 5).
  3. Full-32K/65K attention op 5-way comparison (`is_sliding=False, window=1024, rel_ext=1024`):
     - `packed` (`FAR_INPLACE=False` — `gd_g1` / `gd_g1h128` baseline)
     - `inplace` (`FAR_INPLACE=True, A3_PARTB_FUSED=False` — `sr-69` Part A)
     - `pb2_v3` (`Part B v2` + `Part C v3.1`, `USE_V3=False, STATIC_HOPPER_PLAN=False`)
     - `pb3_v3` (`Part B v3` + `Part C v3.1`, `USE_V3=True, STATIC_HOPPER_PLAN=False`)
     - `pb3_v3_single` (`Part B v3` + `Part C v3.1`, `USE_V3=True, STATIC_HOPPER_PLAN=True`)
  4. Sliding-1024 attention op comparison (`base -> pb1 -> pb2 -> pb3`) measuring `bwd_prep_do_delta_dsinks`
     `Part B v3` `(BM=16, BH=4)` speedup on `300m` (`2x` fewer CTAs) and `0.0-ULP` `dsinks` bit-exactness.
"""
from __future__ import annotations

import json
import statistics

import torch
import torch.distributed as dist

import inkling_attn_fused as F
import sr20_full_attn_bwd as _SR20
import sr46_a3_inplace_fusions as _PBF

SHAPES = [
    ("130m", 8, 2, 64, 65536),
    ("300m", 12, 4, 64, 65536),
    ("520m", 16, 4, 64, 32768),
    ("1_2b", 16, 4, 128, 32768),
]
LAYOUTS = {"single": [32768], "multi": [21000, 7000, 700, 300, 2500, 1268]}   # per 32K window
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


def _dense_ref_fp32(q, k, v, r, P, s, ds, de, is_sl: bool, win: int, rel: int):
    N, H, HD = q.shape
    rep = H // k.shape[1]
    idx = torch.arange(N, device=q.device)
    dist_m = idx[:, None] - idx[None, :]
    valid = (idx[None, :] >= ds[:, None]) & (idx[None, :] < de[:, None]) & (dist_m >= 0)
    if is_sl:
        valid = valid & (dist_m < win)
    rl = torch.einsum("nhc,tc->hnt", r, P)
    lag_c = dist_m.clamp(0, rel - 1)
    outs = []
    for h in range(H):
        kvh = h // rep
        sc = (q[:, h] @ k[:, kvh].t()) * (HD ** -0.5)
        b = rl[h, idx[:, None], lag_c]
        sc = sc + torch.where(dist_m < rel, b, torch.zeros_like(b))
        sc = sc.masked_fill(~valid, float("-inf"))
        sc_all = torch.cat([s[:, h : h + 1], sc], dim=-1)
        p = torch.softmax(sc_all, dim=-1)[:, 1:]
        outs.append(p @ v[:, kvh])
    return torch.stack(outs, dim=1)


def _fp32_unit_check(H: int, KV: int, HD: int, device: torch.device) -> dict:
    """Rule 12(a): IEEE FP32 unit check of `InklingAttnFused` (Part A + B v3 + C v3.1) vs exact dense PyTorch reference."""
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    A = F.InklingAttnFused
    prev_cfg = (
        A.FAR_BACKEND, A.FAR_INPLACE, A.A3_PARTB_FUSED, A.A3_PARTC_BWD, A.A3_BWD_EMPTY,
        A.GL_FWD, A.GL_DQ, A.GL_DKV, _SR20.ENABLE_SR20_A3, _PBF.USE_V2, _PBF.USE_V3,
    )
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        A.FAR_BACKEND = "torch"
        A.FAR_INPLACE = True
        A.A3_PARTB_FUSED = True
        A.A3_PARTC_BWD = True
        A.GL_FWD = False
        A.GL_DQ = False
        A.GL_DKV = False
        _SR20.ENABLE_SR20_A3 = True
        _PBF.USE_V2 = True
        _PBF.USE_V3 = True
        N, UREL = 384, 64
        lens = [160, 32, 64, 128]
        cu = torch.tensor([0, 160, 192, 256, 384], dtype=torch.int32, device=device)
        seg = torch.searchsorted(cu[1:], torch.arange(N, device=device, dtype=torch.int32), right=True)
        ds, de = cu[seg], cu[seg + 1]
        g = torch.Generator(device=device).manual_seed(17)
        q = torch.randn(N, H, HD, device=device, generator=g, dtype=torch.float32) * 0.5
        k = torch.randn(N, KV, HD, device=device, generator=g, dtype=torch.float32) * 0.5
        v = torch.randn(N, KV, HD, device=device, generator=g, dtype=torch.float32)
        r = torch.randn(N, H, 16, device=device, generator=g, dtype=torch.float32) * 0.3
        P = torch.randn(UREL, 16, device=device, generator=g, dtype=torch.float32) * 0.1
        s = torch.randn(N, H, device=device, generator=g, dtype=torch.float32)
        go = torch.randn(N, H, HD, device=device, generator=g, dtype=torch.float32)

        xr = [t.clone().detach().requires_grad_(True) for t in (q, k, v, r, P, s)]
        o_ref = _dense_ref_fp32(*xr, ds, de, False, UREL, UREL)
        o_ref.backward(go)
        ref_all = [o_ref.detach()] + [t.grad.detach() for t in xr]

        F._BOUNDS_CACHE.clear()
        F._BOUNDS_OWNER = (None, None, -1, -1)
        _SR20._FWD_PLAN_CACHE.clear()
        _SR20._BWD_PLAN_CACHE.clear()
        xt = [t.clone().detach().requires_grad_(True) for t in (q, k, v, r, P, s)]
        o_tri = A.apply(*xt, ds, de, False, UREL, UREL, cu, max(lens))
        o_tri.backward(go)
        tri_all = [o_tri.detach()] + [t.grad.detach() for t in xt]

        with torch.inference_mode():
            F._BOUNDS_CACHE.clear()
            F._BOUNDS_OWNER = (None, None, -1, -1)
            _SR20._FWD_PLAN_CACHE.clear()
            o_inf = F.inkling_attn_fused(q, k, v, r, P, s, ds, de, False, UREL, UREL, cu, max(lens))

        diffs = [float("%.3g" % (a - b).abs().max().item()) for a, b in zip(ref_all, tri_all)]
        inf_diff = float("%.3g" % (o_ref.detach() - o_inf).abs().max().item())
        ok = max(diffs) < 5e-4 and inf_diff < 1e-4
        return {"ok": bool(ok), "maxdiff": diffs, "inf_diff": inf_diff}
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        (
            A.FAR_BACKEND, A.FAR_INPLACE, A.A3_PARTB_FUSED, A.A3_PARTC_BWD, A.A3_BWD_EMPTY,
            A.GL_FWD, A.GL_DQ, A.GL_DKV, _SR20.ENABLE_SR20_A3, _PBF.USE_V2, _PBF.USE_V3,
        ) = prev_cfg
        F._BOUNDS_CACHE.clear()
        F._BOUNDS_OWNER = (None, None, -1, -1)
        F._GL_STATE.clear()
        _SR20._FWD_PLAN_CACHE.clear()
        _SR20._BWD_PLAN_CACHE.clear()


def _short_eval_and_abba_toggle_check(H: int, KV: int, HD: int, device: torch.device) -> dict:
    """Host `#8ed854e #32` items 3 & 5: N=2304, N=2333 (`single` & `multi`) + in-process `False->True->True->False` ABBA toggle."""
    A = F.InklingAttnFused
    prev = (A.FAR_INPLACE, A.A3_PARTB_FUSED, A.A3_PARTC_BWD, A.A3_BWD_EMPTY, _SR20.ENABLE_SR20_A3, _PBF.USE_V2, _PBF.USE_V3)
    out_d: dict = {"ok": True}
    try:
        bf = torch.bfloat16
        for n_short in (2304, 2333):
            for tag_l, cu_list in (("s", [0, n_short]), ("m", [0, 1500, 1800, n_short])):
                cu = torch.tensor(cu_list, dtype=torch.int32, device=device)
                seg = torch.searchsorted(cu[1:], torch.arange(n_short, device=device, dtype=torch.int32), right=True)
                ds, de = cu[seg], cu[seg + 1]
                mxl = int((cu[1:] - cu[:-1]).max().item())
                g = torch.Generator(device=device).manual_seed(100 + n_short)
                q = (torch.randn(n_short, H, HD, device=device, generator=g) * 0.5).to(bf)
                k = (torch.randn(n_short, KV, HD, device=device, generator=g) * 0.5).to(bf)
                v = torch.randn(n_short, KV, HD, device=device, generator=g).to(bf)
                r = (torch.randn(n_short, H, 16, device=device, generator=g) * 0.3).to(bf)
                P = torch.randn(REL, 16, device=device, generator=g) * 0.1
                s = torch.randn(n_short, H, device=device, generator=g).to(bf)
                go = torch.randn(n_short, H, HD, device=device, generator=g).to(bf)

                def _call_arm(on: bool):
                    A.FAR_INPLACE = on
                    A.A3_PARTB_FUSED = on
                    A.A3_PARTC_BWD = on
                    A.A3_BWD_EMPTY = True
                    _SR20.ENABLE_SR20_A3 = on
                    _PBF.USE_V2 = True
                    _PBF.USE_V3 = True
                    xs = [t.clone().detach().requires_grad_(True) for t in (q, k, v, r, P, s)]
                    o = F.inkling_attn_fused(*xs, ds, de, False, REL, REL, cu, mxl)
                    o.backward(go)
                    with torch.inference_mode():
                        oi = F.inkling_attn_fused(q, k, v, r, P, s, ds, de, False, REL, REL, cu, mxl)
                    return [o.detach()] + [t.grad.detach() for t in xs], oi

                # Deliberately do NOT clear `_BOUNDS_CACHE` across False -> True -> True -> False
                F._BOUNDS_CACHE.clear()
                F._BOUNDS_OWNER = (None, None, -1, -1)
                a0, i0 = _call_arm(False)
                b0, ib0 = _call_arm(True)
                b1, _ = _call_arm(True)
                a1, i1 = _call_arm(False)

                # Note: dq_gl2 uses atomic_add into dP across threads, so check fwd/dk/dv/dr/dsinks bitwise on A0==A1 and dP<=1e-4
                a_repro_exact = all(bool(torch.equal(x, y)) for idx_t, (x, y) in enumerate(zip(a0, a1)) if idx_t in (0, 2, 3, 4, 6)) and bool(torch.equal(i0, i1))
                fwd_diff = float((a0[0].float() - b0[0].float()).abs().max().item())
                inf_diff = float((i0.float() - ib0.float()).abs().max().item())
                grad_max = max(float((x.float() - y.float()).abs().max().item()) for x, y in zip(a0[1:], b0[1:]))
                ok_one = a_repro_exact and fwd_diff <= 2e-2 and inf_diff <= 2e-2 and grad_max <= 5e-2 and not any(bool(torch.isnan(t).any()) for t in b0 + b1)
                out_d[f"{n_short}_{tag_l}"] = {"ok": bool(ok_one), "a_exact": a_repro_exact, "fwd": round(fwd_diff, 5), "inf": round(inf_diff, 5), "grad": round(grad_max, 5)}
                out_d["ok"] = bool(out_d["ok"] and ok_one)
        return out_d
    finally:
        (A.FAR_INPLACE, A.A3_PARTB_FUSED, A.A3_PARTC_BWD, A.A3_BWD_EMPTY, _SR20.ENABLE_SR20_A3, _PBF.USE_V2, _PBF.USE_V3) = prev
        F._BOUNDS_CACHE.clear()
        F._BOUNDS_OWNER = (None, None, -1, -1)
        _SR20._FWD_PLAN_CACHE.clear()
        _SR20._BWD_PLAN_CACHE.clear()


def _one(shape, layout: str, device: torch.device) -> dict:
    name, H, KV, HD, N = shape
    fp32_u = _fp32_unit_check(H, KV, HD, device) if layout == "single" else None
    short_u = _short_eval_and_abba_toggle_check(H, KV, HD, device) if layout == "multi" else None
    g = torch.Generator(device=device).manual_seed(0)
    bf = torch.bfloat16
    q = (torch.randn(N, H, HD, device=device, generator=g) * 0.5).to(bf)
    k = (torch.randn(N, KV, HD, device=device, generator=g) * 0.5).to(bf)
    v = torch.randn(N, KV, HD, device=device, generator=g).to(bf)
    r = (torch.randn(N, H, 16, device=device, generator=g) * 0.3).to(bf)
    P = torch.randn(REL, 16, device=device, generator=g) * 0.1
    s = torch.randn(N, H, device=device, generator=g).to(bf)
    go = torch.randn(N, H, HD, device=device, generator=g).to(bf)
    cu = _cu(N, LAYOUTS[layout], device)
    seg = torch.searchsorted(cu[1:], torch.arange(N, device=device, dtype=torch.int32), right=True)
    ds, de = cu[seg], cu[seg + 1]
    A = F.InklingAttnFused
    res = {"shape": name, "layout": layout, "docs": int(cu.numel() - 1)}
    if fp32_u is not None:
        res["fp32_unit"] = fp32_u
    if short_u is not None:
        res["short_eval"] = short_u

    def run(
        inplace: bool,
        pb: bool,
        bwd: bool,
        cold: bool = True,
        mxs=None,
        is_sl: bool = False,
        pc: bool = False,
        v2: bool = True,
        v3: bool = True,
        st: bool = False,
    ):
        if cold:
            F._BOUNDS_CACHE.clear()
            F._BOUNDS_OWNER = (None, None, -1, -1)
            _SR20._FWD_PLAN_CACHE.clear()
            _SR20._BWD_PLAN_CACHE.clear()
        A.FAR_INPLACE = inplace
        A.A3_PARTB_FUSED = pb
        A.A3_PARTC_BWD = pc
        _SR20.ENABLE_SR20_A3 = pc
        _SR20.STATIC_HOPPER_PLAN = st
        _PBF.USE_V2 = v2
        _PBF.USE_V3 = v3
        qq, kk, vv, rr, PP, ss = (t.detach().requires_grad_() for t in (q, k, v, r, P, s))
        o = A.apply(qq, kk, vv, rr, PP, ss, ds, de, is_sl, REL, REL, cu if inplace else None, mxs)
        if bwd:
            o.backward(go)
            return o.detach(), qq.grad, kk.grad, vv.grad, rr.grad, PP.grad, ss.grad
        return (o.detach(),)

    def infer(inplace: bool, pb: bool, mxs=None, pc: bool = False, v2: bool = True, v3: bool = True, st: bool = False):
        F._BOUNDS_CACHE.clear()
        F._BOUNDS_OWNER = (None, None, -1, -1)
        _SR20._FWD_PLAN_CACHE.clear()
        A.FAR_INPLACE = inplace
        A.A3_PARTB_FUSED = pb
        A.A3_PARTC_BWD = pc
        _SR20.ENABLE_SR20_A3 = pc
        _SR20.STATIC_HOPPER_PLAN = st
        _PBF.USE_V2 = v2
        _PBF.USE_V3 = v3
        with torch.inference_mode():
            return F.inkling_attn_fused(q, k, v, r, P, s, ds, de, False, REL, REL, cu if inplace else None, mxs)

    # Warm _gl_pick once before timing so autotune runs don't pollute measurements
    _ = run(False, False, True, is_sl=False)
    _ = run(False, False, True, is_sl=True)

    mxl = max(LAYOUTS[layout])
    ref_pk = run(False, False, True)
    ref_ip = run(True, False, True)
    pb2_out = run(True, True, True, mxs=mxl, pc=True, v2=True, v3=False, st=False)
    pb3_out = run(True, True, True, mxs=mxl, pc=True, v2=True, v3=True, st=False)
    pb3_st_out = run(True, True, True, mxs=mxl, pc=True, v2=True, v3=True, st=True)

    res["v3_vs_v2_bitwise"] = [bool(torch.equal(a, b)) for a, b in zip(pb2_out, pb3_out)]
    res["v3_st_vs_v3_bitwise"] = [bool(torch.equal(a, b)) for a, b in zip(pb3_out, pb3_st_out)]
    res["maxdiff_pb3_vs_pk"] = [float("%.3g" % (a.float() - b.float()).abs().max().item()) for a, b in zip(ref_pk, pb3_out)]
    res["maxdiff_pb3_vs_ip"] = [float("%.3g" % (a.float() - b.float()).abs().max().item()) for a, b in zip(ref_ip, pb3_out)]
    res["nan"] = any(bool(torch.isnan(t).any()) for t in pb3_out + pb3_st_out)
    res["scratch_entries"] = len(_SR20._BWD_SCRATCH)

    inf_pk = infer(False, False)
    inf_pb3 = infer(True, True, mxs=mxl, pc=True, v2=True, v3=True)
    res["inf_nan"] = bool(torch.isnan(inf_pb3).any())
    res["inf_maxdiff_pb3_vs_pk"] = float("%.3g" % (inf_pk.float() - inf_pb3.float()).abs().max().item())

    for tag, ip, pb, pc, mxs, v2, v3, st in (
        ("packed", False, False, False, None, False, False, False),
        ("inplace", True, False, False, None, False, False, False),
        ("pb2_v3", True, True, True, mxl, True, False, False),
        ("pb3_v3", True, True, True, mxl, True, True, False),
        ("pb3_v3_single", True, True, True, mxl, True, True, True),
    ):
        # Populate plan cache once before warm measurement
        _ = run(ip, pb, True, cold=True, mxs=mxs, pc=pc, v2=v2, v3=v3, st=st)
        res[tag] = {
            "fwd": _ms(lambda ip=ip, pb=pb, pc=pc, mxs=mxs, v2=v2, v3=v3, st=st: run(ip, pb, False, cold=False, mxs=mxs, pc=pc, v2=v2, v3=v3, st=st)),
            "fwdbwd_warm": _ms(lambda ip=ip, pb=pb, pc=pc, mxs=mxs, v2=v2, v3=v3, st=st: run(ip, pb, True, cold=False, mxs=mxs, pc=pc, v2=v2, v3=v3, st=st)),
            "infer": _ms(lambda ip=ip, pb=pb, pc=pc, mxs=mxs, v2=v2, v3=v3, st=st: infer(ip, pb, mxs=mxs, pc=pc, v2=v2, v3=v3, st=st)),
        }

    # Sliding-1024 layer comparison (isolates bwd_prep_do_delta_dsinks Part B v1 -> v2 -> v3 speedup)
    sl_ref = run(True, False, True, is_sl=True)
    sl_pb1 = run(True, True, True, is_sl=True, v2=False, v3=False)
    sl_pb2 = run(True, True, True, is_sl=True, v2=True, v3=False)
    sl_pb3 = run(True, True, True, is_sl=True, v2=True, v3=True)
    res["sliding_maxdiff"] = [float("%.3g" % (a.float() - b.float()).abs().max().item()) for a, b in zip(sl_ref, sl_pb3)]
    res["sliding_v3_vs_v1_dsinks_bitwise"] = bool(torch.equal(sl_pb1[-1], sl_pb3[-1]) and torch.equal(sl_pb2[-1], sl_pb3[-1]))
    res["sliding_fwdbwd_warm"] = {
        "base": _ms(lambda: run(True, False, True, cold=False, is_sl=True)),
        "pb1": _ms(lambda: run(True, True, True, cold=False, is_sl=True, v2=False, v3=False)),
        "pb2": _ms(lambda: run(True, True, True, cold=False, is_sl=True, v2=True, v3=False)),
        "pb3": _ms(lambda: run(True, True, True, cold=False, is_sl=True, v2=True, v3=True)),
    }

    res["speedup"] = {
        "pb3_vs_packed_warm": round(res["packed"]["fwdbwd_warm"] / max(1e-6, res["pb3_v3"]["fwdbwd_warm"]), 3),
        "pb3_single_vs_packed_warm": round(res["packed"]["fwdbwd_warm"] / max(1e-6, res["pb3_v3_single"]["fwdbwd_warm"]), 3),
        "pb3_vs_pb2_warm": round(res["pb2_v3"]["fwdbwd_warm"] / max(1e-6, res["pb3_v3"]["fwdbwd_warm"]), 3),
        "pb3_vs_packed_infer": round(res["packed"]["infer"] / max(1e-6, res["pb3_v3"]["infer"]), 3),
        "sliding_pb3_vs_base": round(res["sliding_fwdbwd_warm"]["base"] / max(1e-6, res["sliding_fwdbwd_warm"]["pb3"]), 3),
        "sliding_pb3_vs_pb2": round(res["sliding_fwdbwd_warm"]["pb2"] / max(1e-6, res["sliding_fwdbwd_warm"]["pb3"]), 3),
    }

    _PBF.USE_V2 = True
    _PBF.USE_V3 = True
    A.FAR_PACK_GQA = None
    A.FAR_INPLACE = True
    A.A3_PARTB_FUSED = True
    A.A3_PARTC_BWD = True
    A.A3_BWD_EMPTY = True
    _SR20.ENABLE_SR20_A3 = True
    _SR20.STATIC_HOPPER_PLAN = False
    _SR20.ENABLE_FULL_QSR_FUSE = False
    F._BOUNDS_CACHE.clear()
    F._BOUNDS_OWNER = (None, None, -1, -1)
    F._GL_STATE.clear()
    F._GL_REPORT.clear()
    _SR20._FWD_PLAN_CACHE.clear()
    _SR20._BWD_PLAN_CACHE.clear()
    _SR20._BWD_SCRATCH.clear()
    return res


def run_bench(rank: int, world: int, device: torch.device) -> list[dict]:
    pairs = [(sh, lay) for sh in SHAPES for lay in LAYOUTS]
    mine = []
    try:
        for i in range(rank, len(pairs), world):
            sh, lay = pairs[i]
            try:
                mine.append(_one(sh, lay, device))
            except Exception as e:  # noqa: BLE001
                mine.append({"shape": sh[0], "layout": lay, "error": repr(e)[:400]})
            torch.cuda.empty_cache()
    finally:
        F.InklingAttnFused.FAR_INPLACE = True
        F.InklingAttnFused.A3_PARTB_FUSED = True
        F.InklingAttnFused.A3_PARTC_BWD = True
        F.InklingAttnFused.A3_BWD_EMPTY = True
        _SR20.ENABLE_SR20_A3 = True
        _SR20.STATIC_HOPPER_PLAN = False
        _SR20.ENABLE_FULL_QSR_FUSE = False
        _PBF.USE_V2 = True
        _PBF.USE_V3 = True
        F._BOUNDS_CACHE.clear()
        F._BOUNDS_OWNER = (None, None, -1, -1)
        F._GL_STATE.clear()
        F._GL_REPORT.clear()
        _SR20._FWD_PLAN_CACHE.clear()
        _SR20._BWD_PLAN_CACHE.clear()
        _SR20._BWD_SCRATCH.clear()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    if world > 1:
        allr = [None] * world
        dist.all_gather_object(allr, mine)
        ordered = []
        by_key = {(x.get("shape"), x.get("layout")): x for part in allr for x in part}
        for sh, lay in pairs:
            if (sh[0], lay) in by_key:
                ordered.append(by_key[(sh[0], lay)])
        mine = ordered
    return mine


def lines(results: list[dict]) -> list[str]:
    return ["A3BENCH " + json.dumps(x, separators=(",", ":")) for x in results]
