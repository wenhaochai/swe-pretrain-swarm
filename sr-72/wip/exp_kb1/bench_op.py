"""sr-72 group D: op-level H100 timing of data_ref's sliding attention kernels (v1) against sr72_attn_v2 knobs.

Production shape of one sliding layer at N_loc = 32768: H16 KV4 hd64 DR16, REL = window = 1024. Times fwd, dq and dkv
separately for v2 (each knob set), the v1 fwd and v1 bwd (dq + dkv), and plain FA3 varlen with the same masks (no bias,
no sinks) as a lower bound. Every v2 config is first checked against v1 on the same inputs (max rel err over out, dq, dk,
dv, dr, dP), so a fast but wrong config shows up as such.

Env: OP_DOCS = mixed | int, OP_SWEEP = fwd,dq,dkv (which sweeps). Prints `[op] {...}` json lines.
"""
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, "ref")
sys.path.insert(0, REF)
import inkling_attn_fused as V1          # noqa: E402
import inkling_split_band as SB1         # noqa: E402
sys.path.insert(0, HERE)
import sr72_attn_v2 as V2                # noqa: E402

A = V2.InklingAttnFused
DEFAULTS = dict(FWD_TILE=A.FWD_TILE, DQ_TILE=A.DQ_TILE, DKV_TILE=A.DKV_TILE, DP_MODE=A.DP_MODE, MASK_SPLIT=A.MASK_SPLIT,
                NOBIAS=A.NOBIAS)


def knobs(**kw):
    for k, v in dict(DEFAULTS, **kw).items():
        setattr(A, k, v)


def med_ms(fn, reps=10, warm=3):
    for _ in range(warm):
        fn()
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
    for s, e in ev:
        s.record()
        fn()
        e.record()
    torch.cuda.synchronize()
    ts = sorted(s.elapsed_time(e) for s, e in ev)
    return round(ts[len(ts) // 2], 3)


def make_docs(N, docs, dev):
    g = torch.Generator().manual_seed(7)
    if docs == "mixed":
        lens, tot = [], 0
        while tot < N:
            L = int(min(N - tot, max(64, torch.empty(1).log_normal_(8.5, 1.0, generator=g).item())))
            lens.append(L)
            tot += L
    else:
        lens = [N // int(docs)] * int(docs)
        lens[-1] += N - sum(lens)
    cu = torch.tensor([0] + torch.tensor(lens).cumsum(0).tolist(), dtype=torch.int32, device=dev)
    idx = torch.arange(N, dtype=torch.int32, device=dev)
    seg = torch.searchsorted(cu[1:], idx, right=True)
    return cu, cu[seg].contiguous(), cu[seg + 1].contiguous(), max(lens)


def rel(a, b):
    return ((a.float() - b.float()).abs().max() / b.float().abs().max().clamp_min(1e-30)).item()


def main():
    dev = torch.device("cuda")
    N, H, KV, HD, DR, REL, W = 32768, 16, 4, 64, 16, 1024, 1024
    docs = os.environ.get("OP_DOCS", "mixed")
    sweeps = os.environ.get("OP_SWEEP", "fwd,dq,dkv").split(",")
    cu, ds, de, mx = make_docs(N, docs, dev)
    g = torch.Generator(device=dev).manual_seed(0)
    mk = lambda *s, sc=1.0: (torch.randn(*s, generator=g, device=dev) * sc)
    q, k, v = mk(N, H, HD, sc=0.7).bfloat16(), mk(N, KV, HD, sc=0.7).bfloat16(), mk(N, KV, HD).bfloat16()
    r, P, sk = mk(N, H, DR, sc=0.5).bfloat16(), mk(REL, DR, sc=0.05), mk(N, H)
    do = mk(N, H, HD).bfloat16()
    tag = f"N{N}_docs{docs}"

    # v1 reference grads and times
    def v1_fb():
        xs = [t.detach().requires_grad_() for t in (q, k, v, r, P)]
        o = V1.inkling_attn_fused(*xs, sk, ds, de, True, W, REL)
        o.backward(do)
        return [o] + [x.grad for x in xs]
    ref = v1_fb()
    bnd1 = V1.precompute_sliding_bounds(ds, de, N, W, True)
    out = {"tag": tag, "v1_fwd": med_ms(lambda: V1.InklingAttnFused.apply(q, k, v, r, P, sk, ds, de, True, W, REL, bnd1)),
           "v1_fwdbwd": med_ms(v1_fb, reps=6)}
    with torch.inference_mode():
        out["v1_fwd_infer"] = med_ms(lambda: V1.inkling_attn_fused(q, k, v, r, P, sk, ds, de, True, W, REL))
    out["v1_bwd"] = round(out["v1_fwdbwd"] - out["v1_fwd"], 3)
    fa = SB1._load_fa3_iface(torch.cuda.current_device())
    if fa is not None:
        def fa_f():
            o = fa.flash_attn_varlen_func(q, k, v, cu, cu, mx, mx, causal=True, window_size=(W - 1, 0))
            return o[0] if isinstance(o, tuple) else o

        def fa_fb():
            xs = [t.detach().requires_grad_() for t in (q, k, v)]
            o = fa.flash_attn_varlen_func(*xs, cu, cu, mx, mx, causal=True, window_size=(W - 1, 0))
            (o[0] if isinstance(o, tuple) else o).backward(do)
        out["fa3_fwd"], out["fa3_fwdbwd"] = med_ms(fa_f), med_ms(fa_fb, reps=6)
    print("[op] " + json.dumps(out), flush=True)

    sinks_f = sk.float().contiguous()
    P32 = P.float().contiguous()

    def v2_case(name, **kw):
        knobs(**kw)
        res = {"tag": tag, "case": name}
        try:
            if A.NOBIAS == 0 and A.DP_MODE != 2:
                xs = [t.detach().requires_grad_() for t in (q, k, v, r, P)]
                o = V2.inkling_attn_fused(*xs, sk, ds, de, True, W, REL)
                o.backward(do)
                res["err_v1"] = float(f"{max(rel(a, b) for a, b in zip([o] + [x.grad for x in xs], ref)):.2e}")
            kv_lo, (kv_lo_q, q_hi) = V2.precompute_sliding_bounds(ds, de, N, W, True)
            o, lse = V2.launch_fwd(q, k, v, r, P32, sinks_f, ds, kv_lo, True, W, REL)
            delta = (do.float() * o.float()).sum(-1).contiguous()
            dps = torch.zeros((A.N_SLOTS, REL, DR), dtype=torch.float32, device=dev)
            res["fwd"] = med_ms(lambda: V2.launch_fwd(q, k, v, r, P32, sinks_f, ds, kv_lo, True, W, REL))
            res["dq"] = med_ms(lambda: V2.launch_dq(q, k, v, r, P32, do, lse, delta, ds, kv_lo_q, dps, True, W, REL))
            res["dkv"] = med_ms(lambda: V2.launch_dkv(q, k, v, r, P32, do, lse, delta, de, q_hi, True, W, REL))
            res["sum"] = round(res["fwd"] + res["dq"] + res["dkv"], 3)
        except Exception as e:  # noqa: BLE001
            res["err"] = f"{type(e).__name__}: {str(e)[:200]}"
        print("[op] " + json.dumps(res), flush=True)
        return res

    v2_case("default")
    v2_case("nobias", NOBIAS=1)
    v2_case("nosplit", MASK_SPLIT=0)
    if "fwd" in sweeps:
        for t in [(64, 64, 4, 2), (64, 64, 8, 3), (128, 64, 8, 2), (128, 32, 8, 2), (64, 32, 4, 2), (32, 64, 4, 2)]:
            v2_case(f"fwd{t}", FWD_TILE=t)
    if "dq" in sweeps:
        v2_case("dq_dp0", DP_MODE=0)
        v2_case("dq_dp2_skip", DP_MODE=2)
        for t in [(64, 64, 8, 2), (32, 32, 8, 2), (32, 32, 2, 2), (32, 64, 8, 2), (32, 64, 4, 2), (64, 64, 8, 3),
                  (32, 32, 4, 3)]:
            v2_case(f"dq{t}", DQ_TILE=t)
        v2_case("dq(64, 64, 8, 2)dp0", DQ_TILE=(64, 64, 8, 2), DP_MODE=0)
        v2_case("dq(64, 64, 8, 2)dp2", DQ_TILE=(64, 64, 8, 2), DP_MODE=2)
        v2_case("dq(32, 32, 4, 2)dp2", DQ_TILE=(32, 32, 4, 2), DP_MODE=2)
    if "dkv" in sweeps:
        for t in [(64, 64, 8, 2), (32, 64, 4, 2), (32, 128, 8, 2), (64, 128, 8, 2), (16, 64, 4, 2), (32, 32, 4, 2),
                  (32, 64, 8, 3)]:
            v2_case(f"dkv{t}", DKV_TILE=t)
    knobs()


if __name__ == "__main__":
    main()
