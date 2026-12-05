"""sr-72 A1 part A: the dq kernel at head_dim 64 (sr72_attn_dq64._bwd_dq_kernel_a1) against gl2 and v3.
Per variant: outputs vs gl2 (same math: expect ~bitwise dq / dr, dP up to atomic order) and vs v3 on the scaled-bias
problem of _gl_check; interleaved timing rounds (median); then e2e fwd+bwd with the variant as the dq op and an fp32
reference check of the whole op. One shape per process (env HD_*)."""
import json
import os
import statistics
import sys
import time

import torch
import triton

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_hd as B  # noqa: E402
import inkling_attn_fused as F  # noqa: E402
import sr72_attn_dq64 as D  # noqa: E402

E = os.environ
A = F.InklingAttnFused
MODE = E.get("HD_MODE", "ops,e2e")
ROUNDS = int(E.get("HD_ROUNDS", 7))
REPS = int(E.get("HD_REPS", 20))
# name: (LIM, ASYNC, DPH, TB, n_slots, DSB); exact = DPH 1, TB 1
VARIANTS = {"a1": (0, 0, 1, 1, 64, 0), "lim": (1, 0, 1, 1, 64, 0), "async": (0, 1, 1, 1, 64, 0),
            "lim_async": (1, 1, 1, 1, 64, 0), "dsb": (0, 0, 1, 1, 64, 1), "async_dsb": (0, 1, 1, 1, 64, 1),
            "lim_async_dsb": (1, 1, 1, 1, 64, 1), "a1_s256": (0, 0, 1, 1, 256, 0), "async_dsb_s256": (0, 1, 1, 1, 256, 1),
            "st": (0, 0, 2, 1, 64, 0), "nodp": (0, 0, 0, 1, 64, 0), "nodp_async": (0, 1, 0, 1, 64, 0)}
if E.get("HD_VARIANTS"):  # one process per group: a CUDA fault (sticky) only loses its own group
    VARIANTS = {k: VARIANTS[k] for k in E["HD_VARIANTS"].split(",")}
EXACT = [k for k, v in VARIANTS.items() if v[2] == 1 and v[3] == 1]
dev = torch.device("cuda")
say = B.say


def dq_a1(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, var=(0, 0, 1, 1, 64, 0)):
    lim, asy, dph, tb, n_slots, dsb = var
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    BM, BN, NW = A.GL_TILE
    kv_lo, _ = F._block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
    dq, dr = torch.empty_like(q), torch.empty_like(r)
    dps = torch.zeros((n_slots, rel_ext, DR), dtype=torch.float32, device=q.device)
    D._bwd_dq_kernel_a1[(triton.cdiv(N, BM), H)](
        q, k, v, r, P.to(torch.bfloat16).contiguous(), do, lse, delta, doc_start, kv_lo, dq, dr, dps,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
        N, HD ** -0.5, n_slots,
        GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN, LAGW=2 * BN,
        NW=NW, LIM=lim, ASYNC=asy, DPH=dph, TB=tb, DSB=dsb, num_warps=NW)
    return dq, dr, dps.sum(0)


def fn_of(name):
    if name == "v3":
        return F._dq_v3
    if name == "gl2":
        return F._dq_gl2
    var = VARIANTS[name]
    return lambda *a: dq_a1(*a, var=var)


def bwd_args(t, is_sliding, window, scale_bias):
    q, k, v, rs, pw, sinks, ds, de = t
    r = rs.contiguous()
    P = pw.float().contiguous()
    sinks_f = sinks.float().contiguous()
    if scale_bias:      # as _gl_check: bias std ~2, sink-free statistics
        x = r[:4096].float().reshape(-1, r.shape[-1])
        P = (P * max(1.0, 2.0 / float((x @ P.t()).std().clamp_min(1e-6)))).contiguous()
        sinks_f = torch.full_like(sinks_f, -30.0)
    out, lse = F._band_fwd_v3(q, k, v, r, P, sinks_f, ds, de, is_sliding, window, REL)
    g = torch.Generator(device=dev).manual_seed(2)
    do = torch.randn(q.shape, generator=g, device=dev).to(q.dtype)
    delta = (do.float() * out.float()).sum(-1).contiguous()
    return (do, q, k, v, r, P, lse, delta, ds, de, is_sliding, window, REL)


REL = B.REL


def ops(t, is_sliding, window, label):
    names = ["v3", "gl2"] + list(VARIANTS)
    with torch.no_grad():
        ca = bwd_args(t, is_sliding, window, True)
        ref_v3 = F._dq_v3(*ca)
        ref_gl2 = F._dq_gl2(*ca)
        errs = {}
        for nm in names[1:]:
            try:
                o = fn_of(nm)(*ca)
                e3 = [F._cmp(a, b) for a, b in zip(o, ref_v3)]
                e2 = [F._cmp(a, b) for a, b in zip(o, ref_gl2)]
                bit = "".join("=" if torch.equal(a, b) else "~" for a, b in zip(o, ref_gl2))
                # worst rel rms / rel max over dq, dr, dP; bit: '=' bitwise equal to gl2 per output
                errs[nm] = "v3 %.0e/%.0e gl2 %.0e/%.0e %s" % (max(e[0] for e in e3), max(e[1] for e in e3),
                                                            max(e[0] for e in e2), max(e[1] for e in e2), bit)
            except Exception as e:  # noqa: BLE001
                errs[nm] = f"{type(e).__name__}: {str(e)[:120]}"
        say(op=label, check="dq,dr,dP rel rms/max", errs=errs)
        args = bwd_args(t, is_sliding, window, False)
        ok = ["v3"] + [nm for nm in names[1:] if errs[nm].startswith("v3 ")]
        times = {nm: [] for nm in ok}
        for nm in ok:
            F._ms(lambda: fn_of(nm)(*args), 3)
        for _ in range(ROUNDS):
            for nm in ok:
                times[nm].append(F._ms(lambda: fn_of(nm)(*args), REPS))
        med = {nm: round(statistics.median(v), 4) for nm, v in times.items()}
        spread = {nm: round(max(v) - min(v), 4) for nm, v in times.items()}
        base = med.get("gl2")
        say(op=label, ms=" ".join(f"{nm}={m:.3f}" for nm, m in med.items()), max_spread=max(spread.values()),
            x_vs_gl2=" ".join(f"{nm}={base / m:.3f}" for nm, m in med.items()) if base else None)


def _drop_dq():
    for key in [key for key in F._GL_STATE if key[0] == "dq"]:
        del F._GL_STATE[key]


def use_dq(name):
    """route the dq op of InklingAttnFused through `name` (v3, gl2 or an a1 variant); fwd / dkv stay on gl2"""
    _drop_dq()
    A.GL_FWD = A.GL_DQ = A.GL_DKV = True
    orig = F._gl_check

    def pick(op, args):
        if op == "dq":
            return fn_of(name)
        return orig(op, args)
    F._gl_check = pick
    return orig


def e2e(t, is_sliding, window, label, names):
    g = torch.Generator(device=dev).manual_seed(1)
    dout = torch.randn(t[0].shape, generator=g, device=dev).to(torch.bfloat16)
    res, grads = {}, {}
    for nm in names:
        orig = use_dq(nm)
        try:
            out, xs = B.run_apply(t, is_sliding, window)
            out.backward(dout)
            grads[nm] = [out.detach()] + [x.grad.detach() for x in xs]
            torch.cuda.synchronize()
            best = None
            for _ in range(3):
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                for _ in range(10):
                    out, xs = B.run_apply(t, is_sliding, window)
                    out.backward(dout)
                e1.record()
                e1.synchronize()
                ms = e0.elapsed_time(e1) / 10
                best = ms if best is None else min(best, ms)
            res[nm] = round(best, 3)
        except Exception as e:  # noqa: BLE001
            res[nm] = f"{type(e).__name__}: {str(e)[:200]}"
        finally:
            F._gl_check = orig
            _drop_dq()
    gn = ["out", "dq", "dk", "dv", "drs", "dpw", "dsink"]
    errs = {nm: "%.0e (%s)" % max((F._cmp(a, b)[0], n) for n, a, b in zip(gn, grads[nm], grads["gl2"]))
            for nm in grads if nm != "gl2" and "gl2" in grads}
    say(e2e=label, fwd_bwd_ms=res, max_rel_rms_vs_gl2=errs)


def fp32_check(n, names):
    t = B.inputs(n, seed=3)
    q, k, v, rs, pw, sinks, ds, de = t
    g = torch.Generator(device=dev).manual_seed(4)
    dout = torch.randn(q.shape, generator=g, device=dev)
    xs = [x.detach().float().clone().requires_grad_(True) for x in (q, k, v, rs, pw, sinks)]
    gn = ["out", "dq", "dk", "dv", "drs", "dpw", "dsink"]
    for is_sliding, window in ((True, B.WIN), (False, 1 << 30)):
        ref = B.ref_attn(*xs, ds, is_sliding, window)
        ref_g = torch.autograd.grad((ref * dout).sum(), xs)
        row = {}
        for nm in names:
            orig = use_dq(nm)
            try:
                out, ys = B.run_apply(t, is_sliding, window if is_sliding else n)
                gr = torch.autograd.grad((out.float() * dout).sum(), ys)
                row[nm] = " ".join("%.1e" % F._cmp(x, y)[0] for x, y in zip([out] + list(gr), [ref] + list(ref_g)))
            except Exception as e:  # noqa: BLE001
                row[nm] = f"{type(e).__name__}: {str(e)[:200]}"
            finally:
                F._gl_check = orig
                F._GL_STATE.clear()
        say(fp32_ref=("sliding" if is_sliding else "full"), n=n, cols=" ".join(gn), rel_rms_vs_fp32=row)


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    say(dev=torch.cuda.get_device_name(0), mode=MODE, bench="dq64")
    t0 = time.time()
    if "fp32" in MODE:
        fp32_check(int(E.get("HD_NREF", 2048)), ["v3", "gl2"] + EXACT)
    if "ops" in MODE:
        t = B.inputs(B.N)
        ops(t, True, B.WIN, "dq_sliding")
        if "onedoc" in MODE:
            del t
            B.DOCS = "one"
            t = B.inputs(B.N)
            ops(t, True, B.WIN, "dq_sliding_onedoc")
            B.DOCS = "mixed"
        del t
    if "e2e" in MODE:
        t = B.inputs(B.N)
        A.FAR_BACKEND = "fa3"
        for args in ((True, B.WIN, "sliding"), (False, B.N, "full")):
            e2e(t, *args, ["v3", "gl2"] + EXACT)
    say(done=round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
