"""H100 benchmark for the opaque dynamic short conv (inkling_sconv; one GPU; compact summary at the end of the log).

    python3 bench_sconv.py --model-dir <dir with the owner's Inkling model.py> [--out r.json] [--sections ...]

Sections (each guarded):
  equiv   test_equiv.py --device cuda --compile (op vs owner fwd/grads; compiled _full_attn_pre vs eager owner)
  train   test_train_equiv.py --device cuda --compile (equal steps: owner conv, op, 1e-6 jitter control)
  pre     compiled `_full_attn_pre` fwd+bwd at N = 65,536 with the owner conv vs the op (ABBA) + top kernels of each
  trunk   Inkling2Mini.hidden fwd+bwd (compile_blocks, loop checkpointing, fused AttnRes in both arms) owner conv vs op,
          ABBA; peak memory; top kernels of one step per arm
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
import traceback

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import inkling_sconv  # noqa: E402
import inkling_attnres  # noqa: E402

SUMMARY = []
DRY = bool(os.environ.get("BENCH_DRY"))   # cpu_dry.py: CPU smoke of the code paths, numbers meaningless
CONFIGS = {"D512": {}, "D1024": dict(hidden=1024, inter=1344, heads=12, kv_heads=4, loop_gate_rank=32)}


def note(line):
    SUMMARY.append(line)
    print(line, flush=True)


def cuda_ms(fn, iters=20, warmup=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    ts.sort()
    return ts[len(ts) // 2]


def load_model(model_dir, name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(model_dir, "model.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m   # Dynamo resolves globals of compiled functions through sys.modules
    spec.loader.exec_module(m)
    return m


def top_kernels(fn, label, k=10):
    try:
        return _top_kernels(fn, label, k)
    except Exception as e:   # profiling must not hide the timings
        note(f"[profile] {label}: {type(e).__name__}: {str(e)[:200]}")
        return []


def _top_kernels(fn, label, k):
    from torch.profiler import profile, ProfilerActivity
    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU if DRY else ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    ev = [e for e in prof.key_averages() if e.device_time_total > 0]
    ev.sort(key=lambda e: -e.device_time_total)
    tot = sum(e.device_time_total for e in ev) / 1e3
    note(f"[profile] {label}: {tot:.1f} ms CUDA kernel time; top kernels (ms, calls):")
    for e in ev[:k]:
        note(f"[profile]   {e.device_time_total / 1e3:7.2f} {e.count:5d}  {e.key[:110]}")
    return [(e.key, e.device_time_total, e.count) for e in ev[:60]]


def run_sub(script, extra, label):
    t0 = time.time()
    p = subprocess.run([sys.executable, os.path.join(HERE, script), *extra], capture_output=True, text=True,
                       timeout=1200)
    lines = p.stdout.strip().splitlines()
    print("\n".join(lines[-40:]), flush=True)
    note(f"[{label}] rc={p.returncode} {(lines or ['(no output)'])[-1]} ({time.time() - t0:.0f}s)")
    if p.returncode:
        print(p.stderr[-3000:], flush=True)


def sec_pre(args, res):
    """The compiled pre-attention stage of a full-attention layer, alone: owner conv vs op."""
    torch._dynamo.config.cache_size_limit = 64
    N = args.tokens
    for vname in args.variants.split(","):
        arms = {}
        for arm in ("ref", "op"):
            Mx = load_model(args.model_dir, f"pre_{vname}_{arm}")
            if arm == "op":
                inkling_sconv.patch(Mx)
            arms[arm] = torch.compile(Mx._full_attn_pre, dynamic=False)
        c = dict(Mx.CONFIG, **CONFIGS[vname])
        D, H, KV, hd, dr = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["d_rel"]
        g = torch.Generator(device="cuda").manual_seed(0)

        def p(*s):
            return (torch.randn(*s, device="cuda", generator=g) * 0.05).requires_grad_(True)

        ins = [torch.randn(N, D, device="cuda", generator=g).to(torch.bfloat16).requires_grad_(True) for _ in range(3)]
        ws = [p(H * hd, D), p(H * hd), p(KV * hd, D), p(4, 1, KV * hd), p(KV * 4, D), p(KV * hd, D), p(4, 1, KV * hd),
              p(KV * 4, D), p(H, D), p(H * dr, D), p(H * dr)]
        seg = torch.cumsum((torch.rand(N, device="cuda", generator=g) < 1e-3).long(), 0)
        s123 = [(seg[k:] == seg[:-k]).float().unsqueeze(-1) for k in (1, 2, 3)]
        ls = torch.rand(N, device="cuda", generator=g) + 1
        consts = (ls, *s123, H, KV, hd, dr, 2 * hd ** 0.5, 8.0, 1e-6)
        out0 = arms["ref"](*ins, *ws, *consts)
        gos = [torch.randn(o.shape, device="cuda", generator=g).to(o.dtype) for o in out0]
        del out0

        def mk(fn):
            def fb():
                out = fn(*ins, *ws, *consts)
                torch.autograd.backward(list(out), gos)
                for t in ins + ws:
                    t.grad = None
            return fb

        fbs = {k: mk(v) for k, v in arms.items()}
        times = {"ref": [], "op": []}
        for arm in ("ref", "op", "op", "ref") * 3:
            times[arm].append(cuda_ms(fbs[arm], iters=10, warmup=2))
        r, o = (sorted(times[k])[len(times[k]) // 2] for k in ("ref", "op"))
        res.setdefault("pre", []).append({"variant": vname, "ref_ms": r, "op_ms": o, "times": times})
        note(f"[pre] {vname} N={N} compiled _full_attn_pre fwd+bwd: owner conv {r:.3f} ms, op {o:.3f} ms "
             f"({r / o:.2f}x)")
        for arm in ("ref", "op"):
            res.setdefault("pre_profile", []).append(top_kernels(fbs[arm], f"pre {vname} {arm}", k=6))
        del ins, ws, fbs, arms
        torch.cuda.empty_cache()


def sec_trunk(args, res):
    torch._dynamo.config.cache_size_limit = 64
    T = args.tokens // 2
    for vname in args.variants.split(","):
        M = load_model(args.model_dir, f"trunk_{vname}")
        M._BLOCK_AR = inkling_attnres.block_attn_res_ref if DRY else inkling_attnres.block_attn_res
        owner_conv = M.dynamic_sconv
        M.compile_blocks()
        cfg = dict(M.CONFIG, **CONFIGS[vname])
        model = M.Inkling2Mini(dict(cfg, seq_len=T)).cuda()
        model.init_weights(0)
        with torch.no_grad():   # non-zero queries and static taps, as after some training
            for n, p in model.named_parameters():
                if "query" in n or "queries" in n:
                    p.normal_(0, 0.5)
                if "sconv_static" in n:
                    p.normal_(0, 0.1)
        model.c["checkpoint_loop"] = True
        g = torch.Generator(device="cuda").manual_seed(0)
        ids = torch.randint(0, 128000, (2, T), device="cuda", generator=g)
        cu, mx = M.doc_boundaries(ids.cpu())
        ids, cu = ids.flatten(), cu.cuda()
        w = torch.randn(T * 2, cfg["hidden"], device="cuda", generator=g)

        def step():
            h = model.hidden(ids, cu, T)
            (h.float() * w).sum().backward()
            for p in model.parameters():
                p.grad = None

        def use(arm):
            M.dynamic_sconv = inkling_sconv.dynamic_sconv if arm == "op" else owner_conv

        times, peak = {"ref": [], "op": []}, {}
        try:
            for arm in ("ref", "op"):   # compile both arms; peak memory per arm
                use(arm)
                step()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                step()
                torch.cuda.synchronize()
                peak[arm] = torch.cuda.max_memory_allocated() / 2**30
            for arm in ("ref", "op", "op", "ref") * 3:
                use(arm)
                times[arm].append(cuda_ms(step, iters=3, warmup=0))
            r, o = (sorted(times[k])[len(times[k]) // 2] for k in ("ref", "op"))
            res.setdefault("trunk", []).append({"variant": vname, "ref_ms": r, "op_ms": o, "peak_gib": peak,
                                                "times": times})
            note(f"[trunk] {vname} N={2 * T} ckpt=1 fused-AR fwd+bwd: owner conv {r:.1f} ms, op {o:.1f} ms "
                 f"({r / o:.3f}x); peak GiB {peak['ref']:.1f} / {peak['op']:.1f}")
            for arm in ("ref", "op"):
                use(arm)
                res.setdefault("trunk_profile", []).append(top_kernels(step, f"trunk {vname} {arm}", k=12))
        except Exception as e:
            note(f"[trunk] {vname}: {type(e).__name__}: {str(e)[:200]}")
            traceback.print_exc()
        del model, w
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/opt/start/arch/inkling_2_mini")
    ap.add_argument("--out", default="")
    ap.add_argument("--sections", default="equiv,pre,trunk,train")
    ap.add_argument("--variants", default="D512,D1024")
    ap.add_argument("--tokens", type=int, default=65536)   # per GPU: 2 windows of 32K
    args = ap.parse_args()
    res = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__}
    t0 = time.time()
    for s in args.sections.split(","):
        try:
            if s == "equiv":
                run_sub("test_equiv.py", ["--device", "cuda", "--compile", "--model-dir", args.model_dir], "equiv")
            elif s == "train":
                run_sub("test_train_equiv.py", ["--device", "cuda", "--compile", "--model-dir", args.model_dir,
                                                "--hidden", "512", "--vocab", "4096", "--tokens", "8192",
                                                "--window", "1024", "--steps", "20"], "train")
            elif s == "pre":
                sec_pre(args, res)
            elif s == "trunk":
                sec_trunk(args, res)
        except Exception as e:
            traceback.print_exc()
            note(f"[{s}] FAILED {type(e).__name__}: {str(e)[:300]}")
    res["summary"] = SUMMARY
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1, default=str)
    print(f"===== sconv bench summary ({res['gpu']}, torch {res['torch']}, {time.time() - t0:.0f}s) =====", flush=True)
    for ln in SUMMARY:
        print(ln, flush=True)


if __name__ == "__main__":
    main()
