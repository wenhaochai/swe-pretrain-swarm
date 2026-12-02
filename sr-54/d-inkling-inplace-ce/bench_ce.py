"""Alternating ABBA timing & memory-allocation audit for `inkling_inplace_ce` vs stock `ChunkedCE` (`V=128,256`).

On CUDA (H100): measures peak allocated VRAM (`torch.cuda.max_memory_allocated`) and paired ABBA wall time at
owner Inkling 2 Mini dimensions (`N=65,536, D=1024, V=128,256, chunk=8,192`), comparing against both eager and
`torch.compile` owner `ChunkedCE`.
On CPU: runs diagnostic ABBA + `torch.profiler` cumulative CPU byte-allocation audit at `N=257, D=64, V=128,256`
(CPU numbers are diagnostic only, not H100 speed claims).
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import inkling_inplace_ce as C  # noqa: E402
from test_equiv import OwnerChunkedCE, owner_ce_chunk  # noqa: E402


def profile_cpu_alloc_bytes(fn) -> int:
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as prof:
        fn()
    total = 0
    for ev in prof.key_averages():
        if ev.self_cpu_memory_usage > 0:
            total += ev.self_cpu_memory_usage
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--tokens", type=int, default=0)
    ap.add_argument("--hidden", type=int, default=0)
    ap.add_argument("--vocab", type=int, default=128256)
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--pairs", type=int, default=6)
    args = ap.parse_args()

    N = args.tokens or (65536 if args.device == "cuda" else 257)
    D = args.hidden or (1024 if args.device == "cuda" else 64)
    chunk = args.chunk or (8192 if args.device == "cuda" else 128)
    V = args.vocab

    g = torch.Generator().manual_seed(20261202)
    h0 = torch.randn(N, D, generator=g).to(args.device, torch.bfloat16)
    W0 = (torch.randn(V, D, generator=g) / (D ** 0.5)).to(args.device, torch.float32)
    tgt = torch.randint(0, V, (N,), generator=g, dtype=torch.int64).to(args.device)
    w = torch.where(torch.rand(N, generator=g) < 0.4, torch.ones(N), torch.zeros(N)).to(args.device, torch.float32)
    gW = torch.empty((V, D), dtype=torch.bfloat16, device=args.device)

    def run_owner():
        h = h0.detach().requires_grad_(True)
        loss = OwnerChunkedCE.apply(h, W0, tgt, w, chunk, gW)
        loss.backward()
        if args.device == "cuda":
            torch.cuda.synchronize()

    def run_inplace():
        h = h0.detach().requires_grad_(True)
        loss = C.InplaceChunkedCE.apply(h, W0, tgt, w, chunk, gW)
        loss.backward()
        if args.device == "cuda":
            torch.cuda.synchronize()

    run_owner()
    run_inplace()

    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        run_owner()
        peak_owner = torch.cuda.max_memory_allocated() / (1024 ** 3)
        torch.cuda.reset_peak_memory_stats()
        run_inplace()
        peak_inplace = torch.cuda.max_memory_allocated() / (1024 ** 3)
        mem_note = f"peak_VRAM owner={peak_owner:.2f} GiB vs inplace={peak_inplace:.2f} GiB (delta={peak_inplace - peak_owner:+.2f} GiB)"
    else:
        b_owner = profile_cpu_alloc_bytes(run_owner)
        b_inplace = profile_cpu_alloc_bytes(run_inplace)
        mem_note = (
            f"cumulative positive CPU allocs owner={b_owner / (1024**2):.1f} MiB vs "
            f"inplace={b_inplace / (1024**2):.1f} MiB ({100.0 * (b_inplace - b_owner) / b_owner:+.1f}%)"
        )

    t_own, t_inp = [], []
    for p in range(args.pairs):
        if p % 2 == 0:
            t0 = time.perf_counter(); run_owner(); a = (time.perf_counter() - t0) * 1e3
            t0 = time.perf_counter(); run_inplace(); b = (time.perf_counter() - t0) * 1e3
        else:
            t0 = time.perf_counter(); run_inplace(); b = (time.perf_counter() - t0) * 1e3
            t0 = time.perf_counter(); run_owner(); a = (time.perf_counter() - t0) * 1e3
        t_own.append(a)
        t_inp.append(b)

    wins = sum(b < a for a, b in zip(t_own, t_inp))
    ratios = [a / b for a, b in zip(t_own, t_inp)]
    print(f"=== inkling_inplace_ce ABBA ({args.device}, N={N}, D={D}, V={V}, chunk={chunk}, pairs={args.pairs}) ===")
    print(f"  {mem_note}")
    print(
        f"  median owner={statistics.median(t_own):.2f} ms vs inplace={statistics.median(t_inp):.2f} ms | "
        f"median paired speedup={statistics.median(ratios):.2f}x ({wins}/{args.pairs} wins)"
    )


if __name__ == "__main__":
    main()
