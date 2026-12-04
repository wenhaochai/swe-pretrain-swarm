"""sr-72 G1 at head_dim 128: per-op check + timing of the Gluon band kernels against v3 (_gl_check), end-to-end
InklingAttnFused fwd+bwd with Gluon vs v3, and an fp32 reference check. One config per process (env HD_*)."""
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import inkling_attn_fused as F  # noqa: E402

E = os.environ
H, KV, HD = int(E.get("HD_H", 16)), int(E.get("HD_KV", 4)), int(E.get("HD_HD", 128))
N = int(E.get("HD_N", 65536))
DOCS = E.get("HD_DOCS", "mixed")
DR, REL, WIN = 16, 1024, 1024
MODE = E.get("HD_MODE", "ops,e2e")
A = F.InklingAttnFused
A.GL_REPS = int(E.get("HD_REPS", 20))
dev = torch.device("cuda")
tag = f"H{H}/{KV} hd{HD} N{N} {DOCS}"


def say(**kw):
    print("[hd] " + json.dumps(dict(cfg=tag, **kw)), flush=True)


def docs(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    ds = torch.empty(n, dtype=torch.int32)
    de = torch.empty(n, dtype=torch.int32)
    for s0 in range(0, n, 32768):
        e0 = min(n, s0 + 32768)
        if DOCS == "one":
            cuts = [s0, e0]
        else:   # lognormal lengths (median ~2.7k tokens), packed into 32k rows
            cuts = [s0]
            while cuts[-1] < e0:
                ln = int(torch.empty(1).log_normal_(7.9, 1.0, generator=g).clamp(64, 32768).item())
                cuts.append(min(e0, cuts[-1] + ln))
        for a, b in zip(cuts[:-1], cuts[1:]):
            ds[a:b], de[a:b] = a, b
    return ds.to(dev), de.to(dev)


def inputs(n, seed=0):
    g = torch.Generator(device=dev).manual_seed(seed)
    rn = lambda *s: torch.randn(*s, generator=g, device=dev)  # noqa: E731
    q = (rn(n, H, HD) * 1.0).to(torch.bfloat16)
    k = (rn(n, KV, HD) * 1.0).to(torch.bfloat16)
    v = rn(n, KV, HD).to(torch.bfloat16)
    rs = (rn(n, H, DR) * 0.5).to(torch.bfloat16)
    pw = rn(REL, DR) * 0.5
    sinks = rn(n, H) * 0.5
    ds, de = docs(n, seed)
    return q, k, v, rs, pw, sinks, ds, de


def ref_attn(q, k, v, rs, pw, sinks, ds, is_sliding, window):
    n = q.shape[0]
    rep = H // KV
    idx = torch.arange(n, device=dev)
    sc = torch.einsum("qhd,khd->hqk", q.float(), k.float().repeat_interleave(rep, 1)) * HD ** -0.5
    dist = idx[:, None] - idx[None, :]
    rl = (rs.float() @ pw.float().t()).permute(1, 0, 2)
    pb = rl.gather(-1, dist.clamp(0, REL - 1).unsqueeze(0).expand(H, n, n)).masked_fill((dist < 0) | (dist >= REL), 0)
    sc = sc + pb
    bad = (dist < 0) | (idx[None, :] < ds.long()[:, None])
    if is_sliding:
        bad = bad | (dist >= window)
    sc = sc.masked_fill(bad.unsqueeze(0), float("-inf"))
    p = torch.softmax(torch.cat([sc, sinks.float().t().unsqueeze(-1)], -1), -1)[..., :-1]
    return torch.einsum("hqk,khd->qhd", p, v.float().repeat_interleave(rep, 1))


def set_gl(on):
    A.GL_FWD = A.GL_DQ = A.GL_DKV = on
    F._GL_STATE.clear()


def run_apply(t, is_sliding, window):
    q, k, v, rs, pw, sinks, ds, de = t
    xs = [x.detach().clone().requires_grad_(True) for x in (q, k, v, rs, pw, sinks)]
    out = F.InklingAttnFused.apply(*xs, ds, de, is_sliding, window, REL)
    return out, xs


def e2e(t, is_sliding, window, name):
    g = torch.Generator(device=dev).manual_seed(1)
    dout = torch.randn(t[0].shape, generator=g, device=dev).to(torch.bfloat16)
    res, grads = {}, {}
    for on in (False, True):
        set_gl(on)
        out, xs = run_apply(t, is_sliding, window)
        out.backward(dout)
        grads[on] = [out.detach()] + [x.grad.detach() for x in xs]
        torch.cuda.synchronize()
        times = []
        for _ in range(3):
            e0, e1, e2 = (torch.cuda.Event(enable_timing=True) for _ in range(3))
            reps = 10
            fw = bw = 0.0
            for _ in range(reps):
                e0.record()
                out, xs = run_apply(t, is_sliding, window)
                e1.record()
                out.backward(dout)
                e2.record()
                e2.synchronize()
                fw += e0.elapsed_time(e1)
                bw += e1.elapsed_time(e2)
            times.append((fw / reps, bw / reps))
        res["gl" if on else "v3"] = [round(min(x[0] for x in times), 3), round(min(x[1] for x in times), 3)]
    names = ["out", "dq", "dk", "dv", "drs", "dpw", "dsink"]
    errs = {nm: "%.1e" % F._cmp(a, b)[0] for nm, a, b in zip(names, grads[True], grads[False])}
    picked = sorted({f.__name__ for f in F._GL_STATE.values()})
    say(e2e=name, fwd_bwd_ms=res, picked=picked, speedup=round(sum(res["v3"]) / sum(res["gl"]), 3), rel_rms_gl_vs_v3=errs)


def ops(t):
    set_gl(True)
    q, k, v, rs, pw, sinks, ds, de = t
    r = rs.contiguous()
    P = pw.float().contiguous()
    fa = (q, k, v, r, P, sinks.float().contiguous(), ds, de, True, WIN, REL)
    F._gl_check("fwd", fa)
    out, lse = F._band_fwd_v3(*fa)
    g = torch.Generator(device=dev).manual_seed(2)
    do = torch.randn(q.shape, generator=g, device=dev).to(q.dtype)
    delta = (do.float() * out.float()).sum(-1).contiguous()
    ba = (do, q, k, v, r, P, lse, delta, ds, de, True, WIN, REL)
    F._gl_check("dq", ba)
    F._gl_check("dkv", ba)
    out = []
    for m in F._GL_REPORT:
        try:
            out.append(compact(m))
        except Exception:
            out.append(m[:300])
    say(ops=out)


def compact(msg):
    """'[gl] dkv ... ms v3=5.2 | gl2 OK dk=1e-3/2e-3 dv=.. ms=1.5 | gl2s RuntimeError: .. -> _dkv_gl2' -> short form"""
    parts = msg.split(" | ")
    head = parts[0].split()
    res = [head[1], "v3=" + parts[0].split("v3=")[-1]]
    tail = parts[-1].split(" -> ")
    parts[-1] = tail[0]
    for c in parts[1:]:
        w = c.split()
        if len(w) > 1 and w[1] in ("OK", "MISMATCH"):
            mx = max(float(x.split("/")[1]) for x in w[2:-1]) if len(w) > 3 else -1
            res.append(f"{w[0]}={w[-1][3:]}{'' if w[1] == 'OK' else '!MISMATCH'}(max {mx:.0e})")
        else:
            res.append(f"{w[0]}=ERR {' '.join(w[1:])[:80]}")
    return " ".join(res) + " -> " + (tail[1] if len(tail) > 1 else "?")


def fp32_check(n):
    t = inputs(n, seed=3)
    q, k, v, rs, pw, sinks, ds, de = t
    g = torch.Generator(device=dev).manual_seed(4)
    dout = torch.randn(q.shape, generator=g, device=dev)
    xs = [x.detach().float().clone().requires_grad_(True) for x in (q, k, v, rs, pw, sinks)]
    for is_sliding, window in ((True, WIN), (False, 1 << 30)):
        ref = ref_attn(*xs, ds, is_sliding, window)
        ref_g = torch.autograd.grad((ref * dout).sum(), xs)
        row = {}
        for on in (False, True):
            set_gl(on)
            out, ys = run_apply(t, is_sliding, window if is_sliding else n)
            gr = torch.autograd.grad((out.float() * dout).sum(), ys)
            row["gl" if on else "v3"] = {nm: "%.2e" % F._cmp(a, b)[0] for nm, a, b in
                                        zip(["out", "dq", "dk", "dv", "drs", "dpw", "dsink"], [out] + list(gr),
                                            [ref] + list(ref_g))}
        say(fp32_ref=("sliding" if is_sliding else "full"), n=n, rel_rms_vs_fp32=row)


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    say(dev=torch.cuda.get_device_name(0), mode=MODE)
    t0 = time.time()
    if "fp32" in MODE:
        fp32_check(int(E.get("HD_NREF", 2048)))
    if "ops" in MODE:
        t = inputs(N)
        ops(t)
        del t
    if "e2e" in MODE:
        t = inputs(N)
        A.FAR_BACKEND = "fa3"           # never the dense torch far field at this N
        for args in ((True, WIN, "sliding"), (False, N, "full")):
            try:
                e2e(t, *args)
            except Exception as e:  # noqa: BLE001
                say(e2e=args[2], error=f"{type(e).__name__}: {str(e)[:300]}")
    say(done=round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
