"""H100 benchmark for the fused Block AttnRes (one GPU; prints a compact summary at the end of the log).

    python3 bench.py --model-dir <dir with the owner's Inkling model.py> [--out bench.json] [--quick]

Sections (each guarded, so one failure does not hide the others):
  equiv   CUDA forward/gradient equivalence vs the eager reference (test_equiv.py shapes)
  op      one AttnRes call at the trainer's shape (N = 65,536 rows = 2 x 32K windows per GPU): eager reference,
          torch.compile(reference) and the fused kernel; forward and forward+backward time, saved-activation memory
  trunk   Inkling2Mini.hidden forward+backward (compile_blocks on, proxy loss, no optimizer) with the reference vs the
          fused `_BLOCK_AR`, interleaved ABBA, loop checkpointing on and off; step time and peak memory
  train   equal-steps loss trace on GPU (test_train_equiv.py: ref, fused, 1e-6 jitter control)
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
import inkling_attnres as AR  # noqa: E402

SUMMARY = []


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


def sec_equiv(args):
    t0 = time.time()
    p = subprocess.run([sys.executable, os.path.join(HERE, "test_equiv.py"), "--device", "cuda"],
                       capture_output=True, text=True, timeout=900)
    tail = (p.stdout.strip().splitlines() or ["(no output)"])[-1]
    fails = sum("FAIL" in ln for ln in p.stdout.splitlines())
    note(f"[equiv] rc={p.returncode} fails={fails} {tail} ({time.time() - t0:.0f}s)")
    if p.returncode:
        print(p.stdout[-3000:], p.stderr[-3000:], flush=True)


def sec_op(args, res):
    torch._dynamo.config.cache_size_limit = 64
    ref_c = torch.compile(AR.block_attn_res_ref, dynamic=False)
    impls = {"eager": AR.block_attn_res_ref, "compile": ref_c, "fused": AR.block_attn_res}
    N = 65536
    cases = []
    for D in (int(d) for d in args.op_dims.split(",")):
        for nb in ((2, 3) if args.quick else (1, 2, 3, 4, 8)):
            cases += [(D, nb, 1, torch.bfloat16), (D, nb, 1, torch.float32), (D, nb, 3, torch.bfloat16)]
    note("[op] N=65536; ms fwd / fwd+bwd / saved MB per impl (eager | compile | fused); speedup of fused vs eager, compile")
    for D, nb, nq, pdt in cases:
        g = torch.Generator(device="cuda").manual_seed(0)
        blocks = [torch.randn(N, D, device="cuda", generator=g).to(torch.bfloat16).requires_grad_(True)
                  for _ in range(nb)]
        partial = torch.randn(N, D, device="cuda", generator=g).to(pdt).requires_grad_(True)
        query = (torch.randn((D,) if nq == 1 else (nq, 1, D), device="cuda", generator=g)).requires_grad_(True)
        gos = [torch.randn(N, D, device="cuda", generator=g) for _ in range(nq)]
        row = {"D": D, "nb": nb, "nq": nq, "partial": str(pdt)[6:]}
        for name, fn in impls.items():
            try:
                def fwd():
                    return fn(blocks, partial, query, 1e-6)

                def fb():
                    out = fwd()
                    outs = [out] if nq == 1 else list(out)
                    torch.autograd.backward(outs, gos)

                with torch.no_grad():
                    t_f = cuda_ms(fwd)
                t_fb = cuda_ms(fb)
                torch.cuda.synchronize()
                m0 = torch.cuda.memory_allocated()
                keep = fwd()
                torch.cuda.synchronize()
                saved = (torch.cuda.memory_allocated() - m0) / 2**20
                del keep
                row[name] = (round(t_f, 3), round(t_fb, 3), round(saved, 1))
            except Exception as e:   # report and continue
                row[name] = None
                print(f"[op] {name} D={D} nb={nb} nq={nq}: {type(e).__name__}: {e}", flush=True)
            for t in (*blocks, partial, query):
                t.grad = None
        res.setdefault("op", []).append(row)
        e, c, f = row.get("eager"), row.get("compile"), row.get("fused")
        sp = ""
        if e and f:
            sp += f" fused/eager fwd+bwd {e[1] / f[1]:.2f}x"
        if c and f:
            sp += f" fused/compile {c[1] / f[1]:.2f}x"
        note(f"[op] D={D} nb={nb} nq={nq} p={row['partial']:8s} " + " | ".join(
            "-" if v is None else f"{v[0]:.2f}/{v[1]:.2f}/{v[2]:.0f}" for v in (e, c, f)) + sp)
        del blocks, partial, query, gos
        torch.cuda.empty_cache()
    sweep_cfg(args, res)


FWD_SWEEP = [(8, 64, 4), (8, 128, 4), (16, 64, 4), (16, 128, 4), (16, 128, 8), (32, 64, 8), (4, 128, 4), (32, 128, 8)]
BWD_SWEEP = [(8, 64, 4, 16), (8, 64, 4, 4), (8, 128, 4, 16), (16, 64, 4, 8), (16, 128, 8, 8), (4, 128, 4, 32),
             (32, 64, 8, 4)]


def sweep_cfg(args, res):
    """Tile configs for the fused kernels on the common cases (K = 3, 4 single-query; K = 3 three-query)."""
    N = 65536
    dflt = (AR.FWD_CFG, AR.BWD_CFG, AR.BWD_TILES)
    for D in (int(d) for d in args.op_dims.split(",")):
        for nb, nq, pdt in ((2, 1, torch.bfloat16), (3, 1, torch.float32), (2, 3, torch.bfloat16)):
            g = torch.Generator(device="cuda").manual_seed(0)
            blocks = [torch.randn(N, D, device="cuda", generator=g).to(torch.bfloat16).requires_grad_(True)
                      for _ in range(nb)]
            partial = torch.randn(N, D, device="cuda", generator=g).to(pdt).requires_grad_(True)
            query = (torch.randn((D,) if nq == 1 else (nq, 1, D), device="cuda", generator=g)).requires_grad_(True)
            gos = [torch.randn(N, D, device="cuda", generator=g) for _ in range(nq)]

            def fwd():
                return AR.block_attn_res(blocks, partial, query, 1e-6)

            def fb():
                out = fwd()
                torch.autograd.backward([out] if nq == 1 else list(out), gos)

            fw, bw = {}, {}
            for cfg in FWD_SWEEP:
                AR.FWD_CFG = cfg
                try:
                    with torch.no_grad():
                        fw[cfg] = cuda_ms(fwd, iters=10)
                except Exception as e:
                    print(f"[sweep] fwd {cfg}: {type(e).__name__}: {str(e)[:120]}", flush=True)
            AR.FWD_CFG = dflt[0]
            for cfg in BWD_SWEEP:
                AR.BWD_CFG, AR.BWD_TILES = cfg[:3], cfg[3]
                try:
                    bw[cfg] = cuda_ms(fb, iters=10)
                except Exception as e:
                    print(f"[sweep] bwd {cfg}: {type(e).__name__}: {str(e)[:120]}", flush=True)
            AR.BWD_CFG, AR.BWD_TILES = dflt[1], dflt[2]
            # one fused fwd+bwd reads the states 4x and the output grads 2x and writes the grads once
            state_b = (nb * 2 + partial.element_size()) * N * D
            fbytes = 2 * state_b + nq * 4 * N * D
            bbytes = 2 * state_b + 2 * nq * 4 * N * D + state_b // 2
            bf, bb = min(fw, key=fw.get), min(bw, key=bw.get)
            res.setdefault("sweep", []).append({"D": D, "nb": nb, "nq": nq, "fwd": {str(k): v for k, v in fw.items()},
                                                "fwdbwd": {str(k): v for k, v in bw.items()}})
            note(f"[sweep] D={D} nb={nb} nq={nq} p={str(pdt)[6:]}: fwd default {fw.get(dflt[0], -1):.3f} ms, best "
                 f"{bf} {fw[bf]:.3f} ms ({fbytes / fw[bf] / 1e6:.0f} GB/s); fwd+bwd default "
                 f"{bw.get((*dflt[1], dflt[2]), -1):.3f}, best {bb} {bw[bb]:.3f} ms "
                 f"(~{(fbytes + bbytes) / bw[bb] / 1e6:.0f} GB/s)")
            del blocks, partial, query, gos
            torch.cuda.empty_cache()


def load_model(model_dir):
    spec = importlib.util.spec_from_file_location("inkling_model_bench", os.path.join(model_dir, "model.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def sec_trunk(args, res):
    M = load_model(args.model_dir)
    torch._dynamo.config.cache_size_limit = 64
    M.compile_blocks()
    T = 32768
    configs = {"D512": dict(M.CONFIG),
               "D1024": dict(M.CONFIG, hidden=1024, inter=1344, heads=12, kv_heads=4, loop_gate_rank=32)}
    variants = [(v, configs[v]) for v in args.variants.split(",")]
    for vname, cfg in variants:
        model = M.Inkling2Mini(dict(cfg, seq_len=T)).cuda()
        model.init_weights(0)
        with torch.no_grad():   # non-zero AttnRes queries so the depth softmax is not uniform
            for n, p in model.named_parameters():
                if "query" in n or "queries" in n:
                    p.normal_(0, 0.5)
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

        try:   # inference forward (scoring path: no grad), reference vs fused
            inf = {}
            for arm in ("ref", "fused", "ref", "fused"):
                M._BLOCK_AR = AR.block_attn_res_ref if arm == "ref" else AR.block_attn_res
                with torch.no_grad():
                    inf.setdefault(arm, []).append(cuda_ms(lambda: model.hidden(ids, cu, T), iters=5, warmup=1))
            r, f = min(inf["ref"]), min(inf["fused"])
            res.setdefault("infer", []).append({"variant": vname, "ref_ms": r, "fused_ms": f})
            note(f"[infer] {vname} N=65536 no-grad hidden(): ref {r:.1f} ms fused {f:.1f} ms ({r / f:.3f}x)")
        except Exception as e:
            note(f"[infer] {vname}: {type(e).__name__}: {str(e)[:200]}")
        for ckpt in (True, False):
            model.c["checkpoint_loop"] = ckpt
            times = {"ref": [], "fused": []}
            peak = {}
            try:
                for arm in ("ref", "fused"):   # warm-up / compile both arms, peak memory per arm
                    M._BLOCK_AR = AR.block_attn_res_ref if arm == "ref" else AR.block_attn_res
                    step()
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    step()
                    torch.cuda.synchronize()
                    peak[arm] = torch.cuda.max_memory_allocated() / 2**30
                order = ["ref", "fused", "fused", "ref"] * (2 if args.quick else 3)
                for arm in order:
                    M._BLOCK_AR = AR.block_attn_res_ref if arm == "ref" else AR.block_attn_res
                    times[arm].append(cuda_ms(step, iters=3, warmup=0))
                r = sorted(times["ref"])[len(times["ref"]) // 2]
                f = sorted(times["fused"])[len(times["fused"]) // 2]
                res.setdefault("trunk", []).append({"variant": vname, "ckpt": ckpt, "ref_ms": r, "fused_ms": f,
                                                    "peak_gib": peak, "times": times})
                note(f"[trunk] {vname} N=65536 ckpt={int(ckpt)}: fwd+bwd ref {r:.1f} ms fused {f:.1f} ms "
                     f"({r / f:.3f}x); peak GiB ref {peak['ref']:.1f} fused {peak['fused']:.1f}")
            except Exception as e:
                note(f"[trunk] {vname} ckpt={int(ckpt)}: {type(e).__name__}: {str(e)[:200]}")
                torch.cuda.empty_cache()
        try:   # where the rest of the step goes (for group D): top CUDA kernels of one fused-AR step, ckpt on
            model.c["checkpoint_loop"] = True
            M._BLOCK_AR = AR.block_attn_res
            step()
            torch.cuda.synchronize()
            from torch.profiler import profile, ProfilerActivity
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                step()
                torch.cuda.synchronize()
            ev = [e for e in prof.key_averages() if e.device_time_total > 0]
            ev.sort(key=lambda e: -e.device_time_total)
            tot = sum(e.device_time_total for e in ev) / 1e3
            note(f"[profile] {vname} ckpt=1 fused-AR step: {tot:.1f} ms CUDA kernel time; top kernels (ms, calls):")
            for e in ev[:14]:
                note(f"[profile]   {e.device_time_total / 1e3:7.2f} {e.count:5d}  {e.key[:90]}")
            res.setdefault("profile", []).append([(e.key, e.device_time_total, e.count) for e in ev[:60]])
        except Exception as e:
            note(f"[profile] {vname}: {type(e).__name__}: {str(e)[:200]}")
        M._BLOCK_AR = AR.block_attn_res_ref
        del model, w
        torch.cuda.empty_cache()


def sec_train(args):
    t0 = time.time()
    cmd = [sys.executable, os.path.join(HERE, "test_train_equiv.py"), "--device", "cuda", "--model-dir",
           args.model_dir, "--hidden", "512", "--vocab", "4096", "--tokens", "8192", "--window", "1024",
           "--steps", "12" if args.quick else "20"]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    lines = p.stdout.strip().splitlines()
    print("\n".join(lines[-25:]), flush=True)
    note(f"[train] rc={p.returncode} {(lines or ['(no output)'])[-1]} ({time.time() - t0:.0f}s)")
    if p.returncode:
        print(p.stderr[-3000:], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/opt/start/arch/inkling_2_mini")
    ap.add_argument("--out", default="")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--sections", default="equiv,op,trunk,train")
    ap.add_argument("--op-dims", default="512,1024")
    ap.add_argument("--variants", default="D512,D1024")
    args = ap.parse_args()
    res = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__}
    import triton
    res["triton"] = triton.__version__
    t0 = time.time()
    for s in args.sections.split(","):
        try:
            if s == "equiv":
                sec_equiv(args)
            elif s == "op":
                sec_op(args, res)
            elif s == "trunk":
                sec_trunk(args, res)
            elif s == "train":
                sec_train(args)
        except Exception as e:
            traceback.print_exc()
            note(f"[{s}] FAILED {type(e).__name__}: {str(e)[:300]}")
    res["summary"] = SUMMARY
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1, default=str)
    print(f"===== AttnRes bench summary ({res['gpu']}, torch {res['torch']}, triton {res['triton']}, "
          f"{time.time() - t0:.0f}s) =====", flush=True)
    for ln in SUMMARY:
        print(ln, flush=True)


if __name__ == "__main__":
    main()
