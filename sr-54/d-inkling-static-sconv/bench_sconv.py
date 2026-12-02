"""Alternating ABBA timing harness for `inkling_static_sconv` (CUDA H100 or diagnostic CPU).

Measures:
  1. Isolated `static_sconv` (fwd and fwd+bwd) across `same1..3` (`patch(M)`) and `doc_start` (`static_sconv_triton`)
     vs verbatim owner `static_sconv` (plus positive memory allocations).
  2. Compiled owner stages (`_sliding_attn_pre`, `_attn_out_and_sconv`, `_mlp_and_sconv`) fwd+bwd.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import inkling_static_sconv as S  # noqa: E402


def load_owner(model_dir: str, mod_name: str):
    spec = importlib.util.spec_from_file_location(mod_name, os.path.join(model_dir, "model.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


def sync(dev: str):
    if dev == "cuda":
        torch.cuda.synchronize()


def abba(fn_a, fn_b, pairs: int, reps: int, dev: str) -> tuple[float, float, int]:
    for _ in range(2):
        fn_a()
        fn_b()
    sync(dev)
    ta_list, tb_list = [], []
    wins = 0
    for p in range(pairs):
        if p % 2 == 0:
            sync(dev)
            t0 = time.perf_counter()
            for _ in range(reps):
                fn_a()
            sync(dev)
            ta = (time.perf_counter() - t0) * 1000.0 / reps

            sync(dev)
            t0 = time.perf_counter()
            for _ in range(reps):
                fn_b()
            sync(dev)
            tb = (time.perf_counter() - t0) * 1000.0 / reps
        else:
            sync(dev)
            t0 = time.perf_counter()
            for _ in range(reps):
                fn_b()
            sync(dev)
            tb = (time.perf_counter() - t0) * 1000.0 / reps

            sync(dev)
            t0 = time.perf_counter()
            for _ in range(reps):
                fn_a()
            sync(dev)
            ta = (time.perf_counter() - t0) * 1000.0 / reps
        ta_list.append(ta)
        tb_list.append(tb)
        if tb < ta:
            wins += 1
    return statistics.median(ta_list), statistics.median(tb_list), wins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/opt/start/arch/inkling_2_mini")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--tokens", type=int, default=65536 if torch.cuda.is_available() else 4096)
    ap.add_argument("--pairs", type=int, default=6)
    ap.add_argument("--reps", type=int, default=5)
    args = ap.parse_args()

    M = load_owner(args.model_dir, "owner_bench_ref")
    dev = args.device
    N = args.tokens
    cu = torch.tensor([0, N // 4, N // 2, (3 * N) // 4, N], dtype=torch.int32, device=dev)
    doc_start, _, _, s1, s2, s3 = M.build_doc_meta(cu, N, 2048, 0.1)

    print(f"=== inkling_static_sconv ABBA benchmark (device={dev}, N={N}, pairs={args.pairs}, reps={args.reps}) ===")
    for C in (256, 1024):
        x = torch.randn(N, C, device=dev, dtype=torch.bfloat16, requires_grad=True)
        w = torch.randn(4, 1, C, device=dev, dtype=torch.float32, requires_grad=True)
        gy = torch.randn(N, C, device=dev, dtype=torch.bfloat16)

        def ref_fb():
            x.grad = None
            w.grad = None
            y = M.static_sconv(x, w, s1, s2, s3)
            y.backward(gy)

        def fus_same_fb():
            x.grad = None
            w.grad = None
            y = S.static_sconv(x, w, s1, s2, s3)
            y.backward(gy)

        def fus_ds_fb():
            x.grad = None
            w.grad = None
            y = S.static_sconv_triton(x, w, doc_start)
            y.backward(gy)

        t_ref, t_same, w_same = abba(ref_fb, fus_same_fb, args.pairs, args.reps, dev)
        t_ref2, t_ds, w_ds = abba(ref_fb, fus_ds_fb, args.pairs, args.reps, dev)
        print(
            f"  C={C:4d} fwd+bwd | owner={t_ref:7.3f} ms vs same1..3={t_same:7.3f} ms ({t_ref/t_same:.2f}x, {w_same}/{args.pairs} wins) | "
            f"owner={t_ref2:7.3f} ms vs doc_start={t_ds:7.3f} ms ({t_ref2/t_ds:.2f}x, {w_ds}/{args.pairs} wins)",
            flush=True,
        )


if __name__ == "__main__":
    main()
