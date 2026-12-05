"""Area A3 v4 live-stack benchmark & unit verification on `gd_a2 + sac_full + A4 [scan_r32_u1_w1]` (`sr-46` + `sr-20`).

Runs across all 4 ladder shapes x 2 document layouts (8 pairs distributed 1 per rank across 8xH100):
  1. `fp32_unit`: IEEE FP32 unit test of `InklingAttnFused` (Part A + Part B v3 + Part C v3.1) vs exact dense PyTorch reference
     (fwd + 6 grads `dq, dk, dv, dr, dP, dsinks` + `inference_mode`).
  2. `short_eval`: `N=2304` and `N=2333` (`single` & `multi`) + in-process `False -> True -> True -> False` ABBA toggle.
  3. Full-32K/65K attention op 3-way comparison on `gd_a2` (`set_a2_attn_mode("a2")`):
     - `a2_packed` (`A3 off` — live `gd_a2` baseline)
     - `a2_a3` (`A3 on`, `FA3_DETERMINISTIC=False`)
     - `a2_a3_det` (`A3 on`, `FA3_DETERMINISTIC=True`)
     Reports `fwd`, `fwdbwd_warm`, `infer` ms, rerun spread (`run1 vs run2` max abs diff on `[out, dq, dk, dv, dr, dP, dsinks]`),
     cross parity vs `a2_packed`, and `scratch_entries == 0`.
  4. Sliding-1024 attention op comparison on `gd_a2` (`a2_base` vs `a2_pb3`).
  5. `block_1_2b_sac_a4`: Full `1.2B` `sac_full_block` (`is_sliding=False`, `gd_a2 + sac_full + A4 [scan_r32_u1_w1]`)
     forward, backward, and `torch.inference_mode()` parity check (`gd_a2_a4` vs `gd_a2_a4_a3`).
"""
from __future__ import annotations

import json
import statistics

import torch
import torch.distributed as dist

import inkling_attn_fused as F
import inkling_ckpt
import inkling_sconv
import model as M
import sr20_full_attn_bwd as _SR20
import sr43_sac_ckpt
import sr46_a3_inplace_fusions as _PBF

SHAPES = [
    ("130m", 8, 2, 64, 65536),
    ("300m", 12, 4, 64, 65536),
    ("520m", 16, 4, 64, 32768),
    ("1_2b", 16, 4, 128, 32768),
]
LAYOUTS = {"single": [32768], "multi": [21000, 7000, 700, 300, 2500, 1268]}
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
        A.A3_BWD_EMPTY = True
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
    F.set_a2_attn_mode("a2")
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
                v = (torch.randn(n_short, KV, HD, device=device, generator=g)).to(bf)
                r = (torch.randn(n_short, H, 16, device=device, generator=g) * 0.3).to(bf)
                P = torch.randn(REL, 16, device=device, generator=g) * 0.1
                s = torch.randn(n_short, H, device=device, generator=g).to(bf)
                go = torch.randn(n_short, H, HD, device=device, generator=g).to(bf)

                def _call_arm(on: bool):
                    F.set_a3_enabled(on)
                    xs = [t.clone().detach().requires_grad_(True) for t in (q, k, v, r, P, s)]
                    o = F.inkling_attn_fused(*xs, ds, de, False, REL, REL, cu, mxl)
                    o.backward(go)
                    with torch.inference_mode():
                        oi = F.inkling_attn_fused(q, k, v, r, P, s, ds, de, False, REL, REL, cu, mxl)
                    return [o.detach()] + [t.grad.detach() for t in xs], oi

                a0, i0 = _call_arm(False)
                b0, ib0 = _call_arm(True)
                b1, _ = _call_arm(True)
                a1, i1 = _call_arm(False)

                a_repro_exact = all(
                    bool(torch.equal(x, y)) for idx_t, (x, y) in enumerate(zip(a0, a1)) if idx_t in (0, 2, 3, 4, 6)
                ) and bool(torch.equal(i0, i1))
                fwd_diff = float((a0[0].float() - b0[0].float()).abs().max().item())
                inf_diff = float((i0.float() - ib0.float()).abs().max().item())
                grad_max = max(float((x.float() - y.float()).abs().max().item()) for x, y in zip(a0[1:], b0[1:]))
                ok_one = (
                    a_repro_exact
                    and fwd_diff <= 2e-2
                    and inf_diff <= 2e-2
                    and grad_max <= 5e-2
                    and not any(bool(torch.isnan(t).any()) for t in b0 + b1)
                )
                out_d[f"{n_short}_{tag_l}"] = {
                    "ok": bool(ok_one),
                    "a_exact": a_repro_exact,
                    "fwd": round(fwd_diff, 5),
                    "inf": round(inf_diff, 5),
                    "grad": round(grad_max, 5),
                }
                out_d["ok"] = bool(out_d["ok"] and ok_one)
        return out_d
    finally:
        F.set_a3_enabled(False)


def _block_1_2b_sac_a4_check(device: torch.device) -> dict:
    """Full `1.2B` full-attention `Block` (`is_sliding=False`) parity under `gd_a2 + sac_full + A4 [scan_r32_u1_w1]`."""
    prev_ks = M.ACTIVE_KERNEL_SET
    try:
        M.configure_kernel_set("gd_a2_a4")
        inkling_sconv.set_mode(1)
        inkling_ckpt.patch(M)
        sr43_sac_ckpt.install(inkling_ckpt, compile_helpers=False)
        inkling_ckpt.set_mode("sac_full")

        c = dict(
            M.CONFIG,
            layers=18,
            hidden=2048,
            inter=5696,
            heads=16,
            kv_heads=4,
            head_dim=128,
            qk_l2_clip_threshold=16.0,
            seq_len=4096,
            checkpoint_loop=True,
        )
        torch.manual_seed(77)
        blk = M.Block(c, layer_idx=3).to(device)  # layer_idx=3 -> full-attention BlockAttnRes boundary
        assert not blk.is_sliding
        N = 4096
        cu = torch.tensor([0, 2400, 2700, 4096], dtype=torch.int32, device=device)
        mxl = 2400
        ds, de, ls, s1, s2, s3 = M.build_doc_meta(cu, N, c["log_scaling_n_floor"], c["log_scaling_alpha"])
        meta = (ds, de, ls, s1, s2, s3, cu, None, mxl)

        g = torch.Generator(device=device).manual_seed(88)
        h0 = (torch.randn(N, 2048, device=device, generator=g) * 0.25).to(torch.bfloat16)
        nb0 = [(torch.randn(N, 2048, device=device, generator=g) * 0.25).to(torch.bfloat16)]
        go = (torch.randn(N, 2048, device=device, generator=g) * 0.25).to(torch.bfloat16)

        def _exec(ks: str):
            M.configure_kernel_set(ks)
            inkling_sconv.set_mode(1)
            blk.zero_grad(set_to_none=True)
            hh = h0.clone().detach().requires_grad_(True)
            nbs = [t.clone().detach().requires_grad_(True) for t in nb0]
            out, _ = sr43_sac_ckpt.sac_full_block(M, blk, hh, nbs, None, meta)
            out.backward(go)
            p_grads = {n: p.grad.detach().clone() for n, p in blk.named_parameters() if p.grad is not None}
            with torch.inference_mode():
                oi, _ = blk(h0, nb0, None, meta)
            return out.detach().clone(), hh.grad.detach().clone(), p_grads, oi.detach().clone()

        o_off, dh_off, pg_off, oi_off = _exec("gd_a2_a4")
        o_on, dh_on, pg_on, oi_on = _exec("gd_a2_a4_a3")

        fwd_diff = float((o_off.float() - o_on.float()).abs().max().item())
        inf_diff = float((oi_off.float() - oi_on.float()).abs().max().item())
        dh_diff = float((dh_off.float() - dh_on.float()).abs().max().item())
        pg_max = max(float((pg_off[k].float() - pg_on[k].float()).abs().max().item()) for k in pg_off)
        ok = (
            fwd_diff <= 2e-2
            and inf_diff <= 2e-2
            and dh_diff <= 5e-2
            and pg_max <= 1e-1
            and not bool(torch.isnan(o_on).any())
            and not bool(torch.isnan(dh_on).any())
        )
        return {
            "ok": bool(ok),
            "sconv_bwd_128": list(inkling_sconv._default_bwd_cfg(N, 4, 128, paired=True)),
            "fwd_maxdiff": round(fwd_diff, 5),
            "inf_maxdiff": round(inf_diff, 5),
            "dh_maxdiff": round(dh_diff, 5),
            "pgrad_maxdiff": round(pg_max, 5),
        }
    finally:
        M.configure_kernel_set(prev_ks)


def _one(shape, layout: str, device: torch.device) -> dict:
    name, H, KV, HD, N = shape
    fp32_u = _fp32_unit_check(H, KV, HD, device) if layout == "single" else None
    short_u = _short_eval_and_abba_toggle_check(H, KV, HD, device) if layout == "multi" else None
    blk_u = _block_1_2b_sac_a4_check(device) if (name == "1_2b" and layout == "multi") else None

    F.set_a2_attn_mode("a2")
    g = torch.Generator(device=device).manual_seed(0)
    bf = torch.bfloat16
    q = (torch.randn(N, H, HD, device=device, generator=g) * 0.5).to(bf)
    k = (torch.randn(N, KV, HD, device=device, generator=g) * 0.5).to(bf)
    v = (torch.randn(N, KV, HD, device=device, generator=g)).to(bf)
    r = (torch.randn(N, H, 16, device=device, generator=g) * 0.3).to(bf)
    P = torch.randn(REL, 16, device=device, generator=g) * 0.1
    s = torch.randn(N, H, device=device, generator=g).to(bf)
    go = torch.randn(N, H, HD, device=device, generator=g).to(bf)
    cu = _cu(N, LAYOUTS[layout], device)
    seg = torch.searchsorted(cu[1:], torch.arange(N, device=device, dtype=torch.int32), right=True)
    ds, de = cu[seg], cu[seg + 1]
    A = F.InklingAttnFused

    res: dict = {"shape": name, "layout": layout, "docs": int(cu.numel() - 1)}
    if fp32_u is not None:
        res["fp32_unit"] = fp32_u
    if short_u is not None:
        res["short_eval"] = short_u
    if blk_u is not None:
        res["block_1_2b_sac_a4"] = blk_u

    def run(a3_on: bool, bwd: bool, cold: bool = True, mxs=None, is_sl: bool = False, det: bool = False):
        if cold:
            F.set_a3_enabled(a3_on)
        else:
            A.FAR_INPLACE = a3_on
            A.A3_PARTB_FUSED = a3_on
            A.A3_BWD_EMPTY = a3_on
            A.A3_PARTC_BWD = a3_on
            _SR20.ENABLE_SR20_A3 = a3_on
        _SR20.FA3_DETERMINISTIC = bool(det)
        qq, kk, vv, rr, PP, ss = (t.detach().requires_grad_() for t in (q, k, v, r, P, s))
        o = A.apply(qq, kk, vv, rr, PP, ss, ds, de, is_sl, REL, REL, cu if a3_on else None, mxs)
        if bwd:
            o.backward(go)
            return o.detach(), qq.grad, kk.grad, vv.grad, rr.grad, PP.grad, ss.grad
        return (o.detach(),)

    def infer(a3_on: bool, mxs=None):
        F.set_a3_enabled(a3_on)
        with torch.inference_mode():
            return F.inkling_attn_fused(q, k, v, r, P, s, ds, de, False, REL, REL, cu if a3_on else None, mxs)

    # Warm A2 _gl_pick once before timing
    _ = run(False, True, is_sl=False)
    _ = run(False, True, is_sl=True)

    mxl = max(LAYOUTS[layout])
    pk_1 = run(False, True)
    pk_2 = run(False, True, cold=False)
    a3_1 = run(True, True, mxs=mxl, det=False)
    a3_2 = run(True, True, cold=False, mxs=mxl, det=False)
    det_1 = run(True, True, mxs=mxl, det=True)
    det_2 = run(True, True, cold=False, mxs=mxl, det=True)
    _SR20.FA3_DETERMINISTIC = False

    res["rerun_spread_packed"] = [float("%.3g" % (a.float() - b.float()).abs().max().item()) for a, b in zip(pk_1, pk_2)]
    res["rerun_spread_a3"] = [float("%.3g" % (a.float() - b.float()).abs().max().item()) for a, b in zip(a3_1, a3_2)]
    res["rerun_spread_a3_det"] = [float("%.3g" % (a.float() - b.float()).abs().max().item()) for a, b in zip(det_1, det_2)]
    res["maxdiff_a3_vs_packed"] = [float("%.3g" % (a.float() - b.float()).abs().max().item()) for a, b in zip(pk_1, a3_1)]
    res["maxdiff_a3_det_vs_packed"] = [float("%.3g" % (a.float() - b.float()).abs().max().item()) for a, b in zip(pk_1, det_1)]
    res["nan"] = any(bool(torch.isnan(t).any()) for t in a3_1 + det_1)
    res["scratch_entries"] = len(_SR20._BWD_SCRATCH)

    inf_pk = infer(False)
    inf_a3 = infer(True, mxs=mxl)
    res["inf_nan"] = bool(torch.isnan(inf_a3).any())
    res["inf_maxdiff_a3_vs_packed"] = float("%.3g" % (inf_pk.float() - inf_a3.float()).abs().max().item())

    for tag, a3_on, mxs, det in (
        ("a2_packed", False, None, False),
        ("a2_a3", True, mxl, False),
        ("a2_a3_det", True, mxl, True),
    ):
        _ = run(a3_on, True, cold=True, mxs=mxs, det=det)
        res[tag] = {
            "fwd": _ms(lambda a3_on=a3_on, mxs=mxs, det=det: run(a3_on, False, cold=False, mxs=mxs, det=det)),
            "fwdbwd_warm": _ms(lambda a3_on=a3_on, mxs=mxs, det=det: run(a3_on, True, cold=False, mxs=mxs, det=det)),
            "infer": _ms(lambda a3_on=a3_on, mxs=mxs: infer(a3_on, mxs=mxs)),
        }
    _SR20.FA3_DETERMINISTIC = False

    sl_base = run(False, True, is_sl=True)
    sl_pb3 = run(True, True, is_sl=True)
    res["sliding_maxdiff"] = [float("%.3g" % (a.float() - b.float()).abs().max().item()) for a, b in zip(sl_base, sl_pb3)]
    res["sliding_fwdbwd_warm"] = {
        "a2_base": _ms(lambda: run(False, True, cold=False, is_sl=True)),
        "a2_pb3": _ms(lambda: run(True, True, cold=False, is_sl=True)),
    }
    res["speedup"] = {
        "a3_vs_packed_warm": round(res["a2_packed"]["fwdbwd_warm"] / max(1e-6, res["a2_a3"]["fwdbwd_warm"]), 3),
        "a3_det_vs_packed_warm": round(res["a2_packed"]["fwdbwd_warm"] / max(1e-6, res["a2_a3_det"]["fwdbwd_warm"]), 3),
        "a3_vs_packed_infer": round(res["a2_packed"]["infer"] / max(1e-6, res["a2_a3"]["infer"]), 3),
        "sliding_pb3_vs_base": round(res["sliding_fwdbwd_warm"]["a2_base"] / max(1e-6, res["sliding_fwdbwd_warm"]["a2_pb3"]), 3),
    }

    F.set_a3_enabled(True)
    F.set_a2_attn_mode("a2")
    _SR20.FA3_DETERMINISTIC = False
    return res


def run_bench(rank: int, world: int, device: torch.device, import_audit: dict | None = None) -> list[dict]:
    pairs = [(sh, lay) for sh in SHAPES for lay in LAYOUTS]
    mine = []
    try:
        for i in range(rank, len(pairs), world):
            sh, lay = pairs[i]
            try:
                rec = _one(sh, lay, device)
                if rank == 0 and import_audit is not None and not mine:
                    rec["import_audit"] = import_audit
                mine.append(rec)
            except Exception as e:  # noqa: BLE001
                mine.append({"shape": sh[0], "layout": lay, "error": repr(e)[:400]})
            torch.cuda.empty_cache()
    finally:
        _SR20.FA3_DETERMINISTIC = False
        F.set_a3_enabled(True)
        F.set_a2_attn_mode("a2")
        F._GL_STATE.clear()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    if world > 1:
        allr = [None] * world
        dist.all_gather_object(allr, mine)
        ordered = []
        for idx, (sh, lay) in enumerate(pairs):
            src = allr[idx % world] or []
            slot = idx // world
            if slot < len(src):
                ordered.append(src[slot])
        return ordered
    return mine


def lines(records: list[dict]) -> list[str]:
    return [f"[A3_V4_BENCH] {json.dumps(r, sort_keys=True)}" for r in records]
