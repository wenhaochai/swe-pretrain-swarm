# Fused Triton `dx` + single-buffer tap-streamed `dw` for `dynamic_sconv` backward

Pinned `inkling_sconv.dyn_sconv_bwd` runs eager PyTorch inside its custom op (`4` calls per backward at `L3`/`L9` K and V):
1. `_taps` materializes `w: float32[4, N, C]` (`128 MiB` at `N=32768, C=256`).
2. `dw` allocates another `float32[4, N, C]` (`128 MiB`).
3. `dx` executes three sequential `dx[:-lag] += (g[lag:] * w[lag, lag:]) * same` passes.

Why not reduce `d_dyn` and `d_st` in Triton too? A direct probe showed `tl.sum(..., axis=1)` over `HD=64` and `32`-row tile partial sums over `N` use different FP32 reduction trees than PyTorch `sum(-1)` / `sum(1)` (up to `256` / `64` ULP at `N=65, C=256`), and even slicing `prod = g[lag:] * (xf[:-lag] * same)` without the leading `lag` zeros changes PyTorch's `sum(0)` SIMD/CTA alignment at `N>=65`.

`dyn_sconv_bwd_triton.py` splits the responsibilities to keep **bit-exact** parity while dropping both `[4, N, C]` allocations:
- `_dyn_sconv_dx_kernel` (`enable_fp_fusion=False`) computes `dx` in one Triton pass over `(cdiv(N, 16), KV)` with `st_w + dyn_w` in registers (no `w[4, N, C]` allocation).
- `d_dyn` and `d_st` reuse **one** `buf: float32[N, C]` (`32 MiB` at `N=32768, C=256` vs `256 MiB` for `w + dw`), zeroing `buf[:lag]` so PyTorch's `torch.sum(..., out=...)` sees the exact `N`-element alignment and reduction tree of stock `dw[lag]`.

Verification (not installed in `job/` or `/workspace/v2-state-sum56.tar.gz`):
- `python -IB check_dyn_sconv_bwd_triton.py /workspace/firstdiff56/control`: **239,296** forward/gradient elements matched bit-for-bit across 32 FP32/BF16 unit cases (including strided `x` and `gy`), **525,312** `d_dyn`/`d_st` elements matched bit-for-bit at production shape `N=32768, C=256`, and **177,345** hidden/gradient elements matched bit-for-bit on a 12-layer CPU trunk (`4` traced backward calls).
- `python -IB lower_dyn_sconv_bwd_triton.py`: offline SM90 (`cuda:90`) compilation of `_dyn_sconv_dx_kernel` at `C=256, HD=64, N in {4096, 32768}` produced `393` non-NOP SASS instructions (`439` FP32), `40` registers, `0` stack spills, and `0` shared memory. Four per-lag `sum` pairs replace two `[4, ...]` batched `sum` calls, so native H100 latency and peak allocation against stock `dyn_sconv_bwd` remain **unmeasured**. Keep the batched state-sum treatment first.
