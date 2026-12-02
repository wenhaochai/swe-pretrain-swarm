"""sr-72 group D: H100 microbenchmark of the Inkling trunk's attention / short-conv ops vs FA3, run on rank 0 after
training (outside the training loop; synthetic tensors only, no data). Prints `[bench] {...}` json lines.

Cases (fwd+bwd, median ms over a few reps, peak extra memory):
  ink_slide / ink_full   inkling_ref._InklingTritonAttn (rel-lag bias + sinks + GQA), window 1024 / full causal
  fused_slide / _full    inkling_attn_fused (same op, bias computed in-kernel; no [N, H, 1024] tensor); equiv_* = max
                         relative error of out and every gradient vs the reference kernel in bf16
  fa3_slide / fa3_full   FA3 varlen (no bias, no sinks), same shapes, window (1023, 0) / causal
  rel_logits             the [N, H, 1024] bias tensor the Inkling kernel materializes (fwd linear only)
  sconv_eager/compiled   inkling_ref.static_sconv on [N, KV*hd]; kv_short_conv (GAU K/V) on [N, 1024]
"""
import json
import math
import os
import time

import torch
import torch.nn.functional as F


def _cu(n_win: int, T: int, doc_lens, device):
    cuts = [0]
    for w in range(n_win):
        base, pos = w * T, 0
        for L in doc_lens:
            if pos + L >= T:
                break
            pos += L
            cuts.append(base + pos)
        cuts.append(base + T)
    return torch.tensor(sorted(set(cuts)), dtype=torch.int32, device=device)


def _time(fn, reps: int = 5, warm: int = 2):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    return round(ts[len(ts) // 2], 3), round((torch.cuda.max_memory_allocated() - base) / 2**30, 3)


def _flex_cases(q, k, v, rs, rp, sk, do, seg, T, N, H, KV):
    """FlexAttention (Dong et al. 2024) variants: doc+window block mask; rel-lag bias from the materialized
    [N, H, 1024] logits via score_mod gather; per-token sinks merged through the returned LSE."""
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    flex = torch.compile(flex_attention, dynamic=False)
    segl = seg.long()
    REL = 1024

    def mask_fn(win):
        def m(b, h, qi, ki):
            ok = (ki <= qi) & (segl[qi] == segl[ki])
            return ok & (qi - ki < win) if win > 0 else ok
        return m

    bms = {w: create_block_mask(mask_fn(w), None, None, N, N, device=q.device) for w in (1024, -1)}
    dob = do.transpose(0, 1).unsqueeze(0)

    def fl(win, bias, sinks):
        def f():
            qq, kk, vv = (t.transpose(0, 1).unsqueeze(0) for t in (q, k, v))
            score_mod = None
            if bias:
                rl = F.linear(rs, rp.to(rs.dtype))   # [N, H, REL]

                def score_mod(s, b, h, qi, ki):
                    d = qi - ki
                    return s + torch.where(d < REL, rl[qi, h, d.clamp(0, REL - 1)].float(), 0.0)
            o, lse = flex(qq, kk, vv, score_mod=score_mod, block_mask=bms[win], enable_gqa=True, return_lse=True)
            if sinks:
                o = o * torch.sigmoid(lse - sk.t().unsqueeze(0)).unsqueeze(-1).to(o.dtype)
            torch.autograd.backward(o, dob)
            q.grad = k.grad = v.grad = rs.grad = rp.grad = sk.grad = None
        return f

    return {"flex_slide_mask": fl(1024, False, False), "flex_full_mask": fl(-1, False, False),
            "flex_slide_bias_sink": fl(1024, True, True), "flex_full_bias_sink": fl(-1, True, True)}


def run(time_cap: float = 400.0):
    import inkling_attn_fused as IAF
    import inkling_ref as IR
    try:
        import model as M
        M.get_fa3_caps
    except (ImportError, AttributeError):   # stock Inkling trunk: FA3 via the fused module's loader
        class M:
            @staticmethod
            def get_fa3_caps(H, KV, hd):
                f = IAF._fa3_iface()
                return (f or None), True, True

    dev = torch.device("cuda", torch.cuda.current_device())
    t_start = time.perf_counter()
    T, n_win = 32768, 2
    N = T * n_win
    out = {"N": N, "gpu": torch.cuda.get_device_name(dev)}
    layouts = {"1doc": [10**9], "4doc": [8192, 8192, 8192, 8192]}
    shapes = [(12, 4, 64), (16, 16, 64)]   # sr-21/sr-60 style D768 Inkling heads; sr-37 GAU heads
    # BENCH_PART splits the bench across GPUs (train.py runs one part per GPU): all | h12 | h16 | sweep0 | sweep1 |
    # split | split16
    part = os.environ.get("BENCH_PART", "all")
    out["part"] = part
    sweep = part.startswith("sweep")
    split = part.startswith("split")   # split (H12) | split16 (H16): far-field split and dense-bias ("mat") mode
    fourier = part == "fourier"   # near band (Triton) + DCT mid band (FA3) + far (FA3), sr-72 inkling_attn_fourier
    if fourier:
        import inkling_attn_fourier as IAQ
        shapes = [(16, 4, 64), (12, 4, 64)]
    elif part in ("h16", "split16"):
        shapes = shapes[1:]
    elif part != "all":
        shapes = shapes[:1]
    for (H, KV, hd) in shapes:
        fa3, glob_ok, win_ok = M.get_fa3_caps(H, KV, hd)
        if fa3 is not None and H == 12 and part in ("all", "h12"):   # API probe for the far-field split (needs a bwd taking global out/lse)
            try:
                import inspect
                pr = {"attrs": [a for a in dir(fa3) if not a.startswith("__")]}
                for a in ("flash_attn_varlen_func", "_flash_attn_backward", "_flash_attn_forward"):
                    if hasattr(fa3, a):
                        try:
                            pr[a] = str(inspect.signature(getattr(fa3, a)))
                        except Exception as e:  # noqa: BLE001
                            pr[a] = repr(e)
                ops = getattr(fa3, "ops", None)
                if ops is not None:
                    pr["ops"] = [a for a in dir(ops) if not a.startswith("__")]
                print("[bench] " + json.dumps({"fa3_api": pr}), flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[bench] fa3_api probe failed: {e!r}", flush=True)
        for lname, lens in layouts.items():
            if time.perf_counter() - t_start > time_cap:
                break
            cu = _cu(n_win, T, lens, dev)
            mx = int((cu[1:] - cu[:-1]).max())
            idx = torch.arange(N, device=dev, dtype=torch.int32)
            seg = torch.searchsorted(cu[1:], idx, right=True)
            doc_start, doc_end = cu[seg].contiguous(), cu[seg + 1].contiguous()
            g = torch.Generator(device=dev).manual_seed(0)
            q = (torch.randn(N, H, hd, device=dev, generator=g) * 0.5).bfloat16().requires_grad_()
            k = (torch.randn(N, KV, hd, device=dev, generator=g) * 0.5).bfloat16().requires_grad_()
            v = torch.randn(N, KV, hd, device=dev, generator=g).bfloat16().requires_grad_()
            rs = (torch.randn(N, H, 16, device=dev, generator=g) * 0.3).bfloat16().requires_grad_()
            rp = (torch.randn(1024, 16, device=dev, generator=g) * 0.1).requires_grad_()
            sk = torch.zeros(N, H, device=dev).requires_grad_()
            do = torch.randn(N, H, hd, device=dev, generator=g).bfloat16()
            tag = f"H{H}KV{KV}_{lname}"

            def ink(sl):
                def f():
                    o = IR._InklingTritonAttn.apply(q, k, v, rs, rp, sk, doc_start, doc_end, sl, 1024, 1024)
                    torch.autograd.backward(o, do)
                    q.grad = k.grad = v.grad = rs.grad = rp.grad = sk.grad = None
                return f

            def fa(win):
                def f():
                    kw = dict(causal=True)
                    if win > 0:
                        kw["window_size"] = (win - 1, 0)
                    o = fa3.flash_attn_varlen_func(q, k, v, cu, cu, mx, mx, **kw)
                    o = o[0] if isinstance(o, tuple) else o
                    torch.autograd.backward(o, do)
                    q.grad = k.grad = v.grad = None
                return f

            def fa_fwd(win):
                def f():
                    with torch.no_grad():
                        kw = dict(causal=True)
                        if win > 0:
                            kw["window_size"] = (win - 1, 0)
                        fa3.flash_attn_varlen_func(q, k, v, cu, cu, mx, mx, **kw)
                return f

            def ink_fwd(sl):
                def f():
                    with torch.no_grad():
                        IR._InklingTritonAttn.apply(q, k, v, rs, rp, sk, doc_start, doc_end, sl, 1024, 1024)
                return f

            def fused(sl):
                def f():
                    o = IAF.inkling_attn_fused(q, k, v, rs, rp, sk, doc_start, doc_end, sl, 1024, 1024)
                    torch.autograd.backward(o, do)
                    q.grad = k.grad = v.grad = rs.grad = rp.grad = sk.grad = None
                return f

            def fused_fwd(sl):
                def f():
                    with torch.no_grad():
                        IAF.inkling_attn_fused(q, k, v, rs, rp, sk, doc_start, doc_end, sl, 1024, 1024)
                return f

            # bf16 equivalence on H100: fused (in-kernel bias) vs reference Triton kernel, fwd + all grads
            eq_runs = [(sl, "tile") for sl in (True, False)] if not (sweep or split or fourier) else []
            if split:
                eq_runs = [(False, "tile"), (True, "mat"), (False, "mat"), (True, "hyb"), (False, "hyb")]
                if part == "split_hyb":
                    eq_runs = eq_runs[3:]
            for sl, bmode in eq_runs:
                try:
                    res = {}
                    IAF.InklingAttnFused.SPLIT_FAR = split
                    IAF.InklingAttnFused.BIAS_MODE = bmode
                    for nm, fn in (("ref", IR._InklingTritonAttn.apply), ("fused", IAF.inkling_attn_fused)):
                        o = fn(q, k, v, rs, rp, sk, doc_start, doc_end, sl, 1024, 1024)
                        torch.autograd.backward(o, do)
                        res[nm] = [o.detach().float()] + [t.grad.float() for t in (q, k, v, rs, rp, sk)]
                        q.grad = k.grad = v.grad = rs.grad = rp.grad = sk.grad = None
                    errs = {n: round(((a - b).abs().max() / (a.abs().max() + 1e-12)).item(), 5) for n, a, b in
                            zip(["out", "dq", "dk", "dv", "drel", "dP", "dsink"], res["ref"], res["fused"])}
                    out[f"{tag}/equiv_{'slide' if sl else 'full'}{'_split' if split else ''}_{bmode}"] = errs
                except Exception as e:  # noqa: BLE001
                    out[f"{tag}/equiv_{'slide' if sl else 'full'}{'_split' if split else ''}_{bmode}"] = \
                        f"ERR {type(e).__name__}: {str(e)[:160]}"
                finally:
                    IAF.InklingAttnFused.SPLIT_FAR = False
                    IAF.InklingAttnFused.BIAS_MODE = "tile"

            cases = {"ink_slide": ink(True), "ink_full": ink(False),
                     "fused_slide": fused(True), "fused_full": fused(False),
                     "ink_slide_fwd": ink_fwd(True), "ink_full_fwd": ink_fwd(False),
                     "fused_slide_fwd": fused_fwd(True), "fused_full_fwd": fused_fwd(False)}
            if fa3 is not None:
                cases["fa3_full"] = fa(-1)
                cases["fa3_full_fwd"] = fa_fwd(-1)
                if win_ok:
                    cases["fa3_slide"] = fa(1024)
                    cases["fa3_slide_fwd"] = fa_fwd(1024)
            cases["rel_logits_fwd"] = lambda: F.linear(rs.detach(), rp.detach().bfloat16())
            if sweep:
                cases = {}
            elif fourier:
                def four(sl, fwd_only=False):
                    def f():
                        if fwd_only:
                            with torch.no_grad():
                                IAQ.inkling_attn_fourier(q, k, v, rs, rp, sk, doc_start, doc_end, sl, 1024, 1024)
                            return
                        o = IAQ.inkling_attn_fourier(q, k, v, rs, rp, sk, doc_start, doc_end, sl, 1024, 1024)
                        torch.autograd.backward(o, do)
                        q.grad = k.grad = v.grad = rs.grad = rp.grad = sk.grad = None
                    return f
                SP = dict(SPLIT_FAR=True)
                cases = {"fourier_slide": four(True), "fourier_full": four(False), "fourier_slide_fwd": four(True, True),
                         "fused_slide": fused(True), "fused_full_split": ("attrs", SP, fused(False)),
                         "ink_slide": ink(True), "ink_full": ink(False)}
                for nm, cfgf in (("f16", dict(NFREQ=16)), ("near128", dict(NEAR=128)), ("near32", dict(NEAR=32)),
                                 ("f16_near128", dict(NFREQ=16, NEAR=128))):
                    cases[f"fourier_slide_{nm}"] = ("fattrs", cfgf, four(True))
                cases["fourier_slide_hyb"] = ("attrs", dict(BIAS_MODE="hyb"), four(True))
                if fa3 is not None:
                    cases.update({"fa3_slide": fa(1024), "fa3_full": fa(-1), "fa3_slide_fwd": fa_fwd(1024)})
                    qa = torch.cat([q.detach(), q.detach()], -1).requires_grad_()   # FA3 at head dim 128
                    ka = torch.cat([k.detach(), k.detach()], -1).requires_grad_()
                    va = torch.cat([v.detach(), v.detach()], -1).requires_grad_()
                    doa = torch.cat([do, do], -1)

                    def fa128():
                        o = fa3.flash_attn_varlen_func(qa, ka, va, cu, cu, mx, mx, causal=True, window_size=(1023, 0))
                        o = o[0] if isinstance(o, tuple) else o
                        torch.autograd.backward(o, doa)
                        qa.grad = ka.grad = va.grad = None
                    cases["fa3_slide_hd128"] = fa128
            elif split:
                SP, MT, HY = dict(SPLIT_FAR=True), dict(SPLIT_FAR=True, BIAS_MODE="mat"), dict(SPLIT_FAR=True, BIAS_MODE="hyb")
                cases = {"ink_full": ink(False), "fused_full": fused(False), "fused_full_split": ("attrs", SP, fused(False)),
                         "fused_full_fwd": fused_fwd(False), "fused_full_split_fwd": ("attrs", SP, fused_fwd(False)),
                         "fused_slide": fused(True), "fused_slide_mat": ("attrs", MT, fused(True)),
                         "fused_full_split_mat": ("attrs", MT, fused(False)),
                         "fused_slide_mat_fwd": ("attrs", MT, fused_fwd(True)), "ink_slide": ink(True),
                         "fused_slide_hyb": ("attrs", HY, fused(True)), "fused_full_split_hyb": ("attrs", HY, fused(False))}
                if part == "split_hyb":   # hyb tile probes first (dq has no inverse gather: BM 64 may compile)
                    cases = {k2: v2 for k2, v2 in cases.items() if "hyb" in k2 or k2 in ("fused_slide", "ink_slide")}
                    for ft, bt in (((64, 64, 8, 2), (64, 64, 8, 2)), ((64, 64, 8, 2), (32, 32, 4, 2)),
                                   ((128, 64, 8, 2), (64, 64, 4, 2)), ((64, 64, 8, 2), (32, 64, 4, 2))):
                        nm = "_".join("x".join(map(str, t)) for t in (ft, bt))
                        cases[f"fused_slide_hyb_{nm}"] = ("attrs", dict(HY, FWD_TILE=ft, BWD_TILE=bt), fused(True))
                        cases[f"fused_full_split_hyb_{nm}"] = ("attrs", dict(HY, FWD_TILE=ft, BWD_TILE=bt), fused(False))
                for ft, bt in () if part == "split_hyb" else (((128, 64, 8, 2), (32, 64, 8, 2)), ((64, 64, 8, 2), (32, 32, 4, 2)),
                               ((32, 32, 4, 2), (32, 32, 4, 2)), ((128, 64, 4, 2), (32, 64, 4, 2)),
                               # mat mode has no tl.gather: probe the BM >= 64 backward tiles (wgmma) that fail in tile mode
                               ((128, 64, 8, 2), (64, 64, 8, 2)), ((128, 64, 8, 2), (64, 64, 4, 2)),
                               ((128, 128, 8, 2), (64, 128, 8, 2))):
                    nm = "_".join("x".join(map(str, t)) for t in (ft, bt))
                    cases[f"fused_slide_mat_{nm}"] = ("attrs", dict(MT, FWD_TILE=ft, BWD_TILE=bt), fused(True))
                    cases[f"fused_full_split_mat_{nm}"] = ("attrs", dict(MT, FWD_TILE=ft, BWD_TILE=bt), fused(False))
                # cost of the band bias: rel_ext 16 leaves only the diagonal tiles in the band (same masks, window 1024)
                rp16 = rp.detach()[:16].clone().requires_grad_()

                def rel16(fn):
                    def f():
                        o = fn(q, k, v, rs, rp16, sk, doc_start, doc_end, True, 1024, 16)
                        torch.autograd.backward(o, do)
                        q.grad = k.grad = v.grad = rs.grad = rp16.grad = sk.grad = None
                    return f
                cases["fused_slide_rel16"] = rel16(IAF.inkling_attn_fused)
                cases["ink_slide_rel16"] = rel16(IR._InklingTritonAttn.apply)
                if fa3 is not None:
                    cases["fa3_full"] = fa(-1)
            elif H == 12 and not fourier:
                try:
                    cases.update(_flex_cases(q, k, v, rs, rp, sk, do, seg, T, N, H, KV))
                except Exception as e:  # noqa: BLE001
                    out[f"{tag}/flex"] = f"ERR {type(e).__name__}: {str(e)[:120]}"
            if H == 12 and part not in ("h12", "split", "split16", "fourier"):
                for i, cfg in enumerate((((64, 64, 8, 2), (64, 64, 8, 2)), ((64, 64, 4, 2), (64, 64, 4, 2)),
                            ((32, 64, 8, 2), (32, 64, 8, 2)), ((32, 32, 4, 2), (32, 32, 4, 2)),
                            ((128, 64, 8, 2), (32, 64, 8, 2)), ((64, 64, 8, 3), (32, 64, 8, 3)))):
                    if part in ("sweep0", "sweep1") and i % 2 != int(part[-1]):
                        continue
                    nm = "_".join("x".join(map(str, t)) for t in cfg)
                    cases[f"fused_full_{nm}"] = ("cfg", cfg, fused(False))
                    cases[f"fused_slide_{nm}"] = ("cfg", cfg, fused(True))
            for name, fn in cases.items():
                if time.perf_counter() - t_start > time_cap:
                    break
                saved = (IAF.InklingAttnFused.FWD_TILE, IAF.InklingAttnFused.BWD_TILE)
                try:
                    if isinstance(fn, tuple) and fn[0] == "fattrs":
                        saved_f = (IAQ.FourierCfg.NEAR, IAQ.FourierCfg.NFREQ)
                        for a, val in fn[1].items():
                            setattr(IAQ.FourierCfg, a, val)
                        try:
                            out[f"{tag}/{name}"] = _time(fn[2])
                        finally:
                            IAQ.FourierCfg.NEAR, IAQ.FourierCfg.NFREQ = saved_f
                        continue
                    if isinstance(fn, tuple) and fn[0] == "attrs":
                        for a, val in fn[1].items():
                            setattr(IAF.InklingAttnFused, a, val)
                        fn = fn[2]
                    elif isinstance(fn, tuple):
                        IAF.InklingAttnFused.FWD_TILE, IAF.InklingAttnFused.BWD_TILE = fn[1]
                        fn = fn[2]
                    out[f"{tag}/{name}"] = _time(fn)
                except Exception as e:  # noqa: BLE001
                    out[f"{tag}/{name}"] = f"ERR {type(e).__name__}: {str(e)[:120]}"
                finally:
                    IAF.InklingAttnFused.FWD_TILE, IAF.InklingAttnFused.BWD_TILE = saved
                    IAF.InklingAttnFused.SPLIT_FAR = False
                    IAF.InklingAttnFused.BIAS_MODE = "tile"
            print("[bench] " + json.dumps({"part": part, **{k2: v2 for k2, v2 in out.items() if k2.startswith(tag)}}), flush=True)
            del q, k, v, rs, rp, sk, do
            torch.cuda.empty_cache()

    if part in ("all", "h16"):
        # short convs: Inkling static_sconv on K/V width 256 and GAU kv_short_conv on width 1024
        try:
            x = torch.randn(N, 256, device=dev).bfloat16().requires_grad_()
            w3 = (torch.randn(4, 1, 256, device=dev) * 0.02).requires_grad_()
            same = [torch.ones(N - j, 1, device=dev) for j in (1, 2, 3)]
            dy = torch.randn(N, 256, device=dev).bfloat16()
            sc_c = torch.compile(IR.static_sconv, dynamic=False)

            def sc(fn):
                def f():
                    y = fn(x, w3, *same)
                    torch.autograd.backward(y, dy)
                    x.grad = w3.grad = None
                return f

            out["sconv256_eager"] = _time(sc(IR.static_sconv))
            out["sconv256_compiled"] = _time(sc(sc_c))
            x2 = torch.randn(N, 1024, device=dev).bfloat16().requires_grad_()
            w2 = (torch.randn(3 * 1024, device=dev) * 0.02).requires_grad_()
            dk = torch.ones(N, dtype=torch.bool, device=dev)
            keeps = M.sconv_keep_masks(dk, 3)
            dy2 = torch.randn(N, 1024, device=dev).bfloat16()
            kv_c = torch.compile(M.kv_short_conv, dynamic=False)

            def kvf(fn):
                def f():
                    y = fn(x2, w2, keeps)
                    torch.autograd.backward(y, dy2)
                    x2.grad = w2.grad = None
                return f

            out["kvconv1024_eager"] = _time(kvf(M.kv_short_conv))
            out["kvconv1024_compiled"] = _time(kvf(kv_c))
            # bandwidth floor: one read + one write of x and dy in bf16 (fwd + bwd ~ 4 passes)
            out["sconv256_floor_ms"] = round(4 * N * 256 * 2 / 3.0e12 * 1e3, 3)
            out["kvconv1024_floor_ms"] = round(4 * N * 1024 * 2 / 3.0e12 * 1e3, 3)
        except Exception as e:  # noqa: BLE001
            out["sconv"] = f"ERR {type(e).__name__}: {str(e)[:160]}"
    out["bench_wall_s"] = round(time.perf_counter() - t_start, 1)
    print("[bench] " + json.dumps({k2: v2 for k2, v2 in out.items() if "/" not in k2}), flush=True)
    return out


if __name__ == "__main__":
    run(float(os.environ.get("BENCH_CAP", "400")))
