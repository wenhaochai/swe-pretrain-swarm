"""H100 benchmark for attention-aware loop checkpointing (inkling_ckpt; one GPU; compact summary at the end of the log).

    python3 bench_ckpt.py --model-dir <dir with the owner's Inkling model.py> [--out r.json] [--sections ...]

Sections (each guarded):
  equiv   test_ckpt_equiv.py --device cuda --compile (equal steps: owner checkpointing, split checkpoint, no checkpoint)
  trunk   Inkling2Mini.hidden fwd+bwd (compile_blocks, fused AttnRes + sconv op in all arms) owner checkpointing vs split,
          ABBA; peak memory; no-checkpoint reference if it fits; top kernels of one step per arm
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
import inkling_ckpt  # noqa: E402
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
    for ln in lines[:-1]:
        if ln.startswith(("attention forwards", "peak GiB")):
            note(f"[{label}] {ln}")
    note(f"[{label}] rc={p.returncode} {(lines or ['(no output)'])[-1]} ({time.time() - t0:.0f}s)")
    if p.returncode:
        print(p.stderr[-3000:], flush=True)


def sec_trunk(args, res):
    torch._dynamo.config.cache_size_limit = 64
    T = args.tokens // 2
    for vname in args.variants.split(","):
        M = load_model(args.model_dir, f"trunk_{vname}")
        M._BLOCK_AR = inkling_attnres.block_attn_res_ref if DRY else inkling_attnres.block_attn_res
        inkling_sconv.patch(M)
        owner_ckpt = M.grad_ckpt
        split_ckpt = inkling_ckpt.patch(M).grad_ckpt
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
            model.c["checkpoint_loop"] = arm != "none"
            M.grad_ckpt = split_ckpt if arm == "split" else owner_ckpt

        times, peak = {"owner": [], "split": []}, {}
        try:
            for arm in ("owner", "split"):   # compile; peak memory per arm
                use(arm)
                step()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                step()
                torch.cuda.synchronize()
                peak[arm] = torch.cuda.max_memory_allocated() / 2**30
            for arm in ("owner", "split", "split", "owner") * 3:
                use(arm)
                times[arm].append(cuda_ms(step, iters=3, warmup=0))
            r, o = (sorted(times[k])[len(times[k]) // 2] for k in ("owner", "split"))
            res.setdefault("trunk", []).append({"variant": vname, "owner_ms": r, "split_ms": o, "peak_gib": peak,
                                                "times": times})
            note(f"[trunk] {vname} N={2 * T} fused-AR+sconv-op fwd+bwd: owner ckpt {r:.1f} ms, split ckpt {o:.1f} ms "
                 f"({r / o:.3f}x); peak GiB {peak['owner']:.1f} / {peak['split']:.1f}")
            for arm in ("owner", "split"):
                use(arm)
                res.setdefault("trunk_profile", []).append(top_kernels(step, f"trunk {vname} {arm}", k=12))
        except Exception as e:
            note(f"[trunk] {vname}: {type(e).__name__}: {str(e)[:200]}")
            traceback.print_exc()
        if args.no_ckpt:   # upper bound: no loop checkpointing at all (may not fit)
            try:
                use("none")
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                n_ms = cuda_ms(step, iters=3, warmup=1)
                n_pk = torch.cuda.max_memory_allocated() / 2**30
                note(f"[trunk] {vname} N={2 * T} no checkpointing: {n_ms:.1f} ms, peak GiB {n_pk:.1f}")
            except Exception as e:
                note(f"[trunk] {vname} no checkpointing: {type(e).__name__}: {str(e)[:120]}")
            use("owner")
        del model, w
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/opt/start/arch/inkling_2_mini")
    ap.add_argument("--out", default="")
    ap.add_argument("--sections", default="equiv,trunk")
    ap.add_argument("--variants", default="D512,D1024")
    ap.add_argument("--tokens", type=int, default=65536)   # per GPU: 2 windows of 32K
    ap.add_argument("--no-ckpt", type=int, default=0)
    ap.add_argument("--equiv-args", default="--hidden 512 --vocab 4096 --tokens 8192 --window 1024 --steps 20")
    args = ap.parse_args()
    res = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__}
    t0 = time.time()
    for s in args.sections.split(","):
        try:
            if s == "equiv":
                run_sub("test_ckpt_equiv.py", ["--device", "cuda", "--compile", "--model-dir", args.model_dir,
                                               *args.equiv_args.split()], "equiv")
            elif s == "trunk":
                sec_trunk(args, res)
        except Exception as e:
            traceback.print_exc()
            note(f"[{s}] FAILED {type(e).__name__}: {str(e)[:300]}")
    res["summary"] = SUMMARY
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1, default=str)
    print(f"===== ckpt bench summary ({res['gpu']}, torch {res['torch']}, {time.time() - t0:.0f}s) =====", flush=True)
    for ln in SUMMARY:
        print(ln, flush=True)


if __name__ == "__main__":
    main()
