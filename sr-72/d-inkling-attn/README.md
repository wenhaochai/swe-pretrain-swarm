# sr-72/d-inkling-attn: Inkling attention with in-kernel relative lag bias (group D, issue 2270370)

`inkling_attn_fused.py` is a drop-in replacement for `_InklingTritonAttn.apply` in
`/opt/start/arch/inkling_2_mini/model.py`. It has the same arguments and returns the same gradients for q, k, v,
rel_states, rel_proj_w and sinks:

```python
from inkling_attn_fused import inkling_attn_fused
out = inkling_attn_fused(q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext)
```

## What changes

- **Bias computed in the tile.** The reference builds `rel_logits = rel_states @ rel_proj_w.T` as a dense
  `[N, H, rel_ext]` tensor on every visit. With N = 65,536 and H = 12 that is 1.6 GB in bf16, recomputed in the
  backward, plus an fp32 gradient of 3.2 GB. Here each (q-tile, k-tile) pair that touches lags below `rel_ext`
  computes `T = r_tile[BM,16] @ rel_proj[16, lag band of BM+BN]` with one `tl.dot`. It then picks
  `bias[m,n] = T[m, m−n+BN−1]` with `tl.gather`. Tiles past the band skip this step.
- **Backward without the big tensor.** `dT` is recovered from `ds` by the inverse gather.
  - `d_rel_states` accumulates in registers.
  - `d_rel_proj` accumulates through 64 striped fp32 slots of `[rel_ext, 16]` (atomic adds), summed at the end.
- **Loop bounds per block are precomputed on the host** (`_block_bounds`).
- **Tiles.** Forward and backward have separate settings, `InklingAttnFused.FWD_TILE` and `BWD_TILE`, each
  `(BM, BN, warps, stages)`. The defaults are forward `(64, 64, 8, 2)` and backward `(32, 64, 8, 2)`. The backward
  recomputes its own block bounds.
- **sm_90 compile fix (from sr-68, 2270370#4).** The dq kernel had used `pseg`/`pm` from one `if band:` block in a
  second one. That fails SSA dominance when compiled for real CUDA. It now has a single `if band: ... else: ...`.
  The rel-bias backward dots also run in the input dtype (bf16), like `ds → dq`.
- **Rolled GQA loop in dkv (from sr-59, 2270370#6).** The loop is `range` instead of `tl.static_range`.
- `sm90_compile.py` compiles all three kernels offline for sm_90 (no GPU needed) and prints `cuobjdump -res-usage`.
  Shared memory and spill stack, bf16, H12/KV4, REL 1024, sliding (full attention is within a few bytes):

  | tiles (BM×BN, warps) | fwd smem / spill | dq smem / spill | dkv (rolled GQA) smem / spill |
  |---|---|---|---|
  | 64×64, 4 warps, static GQA (old default) | 51 KB / 592 B | 63 KB / 1880 B | 75 KB / 2024 B |
  | 64×64, 8 warps | 51 KB / 0 | 63 KB / 728 B | 58 KB / 616 B |
  | 32×64, 8 warps | 21 KB / 0 | 30 KB / 16 B | 30 KB / 24 B |
  | 32×32, 4 warps | 13 KB / 0 | 19 KB / 0 | 19 KB / 136 B |

  The stock reference dkv kernel spills 1592 bytes (sr-68). fp32 interpreter equivalence passes for tile pairs
  64/32×64, 32×32/32×32 and 128/64×64 (worst error ≤ 6.9e-7).
- **On H100, backward tiles with BM = 64 do not compile** (`PassManager::run failed` in TritonGPUPipeline for
  `_bwd_dq_kernel`), although the offline sm_90 compile above succeeds. Keep the backward BM at 32.

## Optional modes (off by default; CPU exact, H100 results pending in sr-72 job 3)

Both are class attributes, so they can be set once at import time:

```python
from inkling_attn_fused import InklingAttnFused
InklingAttnFused.SPLIT_FAR = True     # full layers: band kernel (lags < rel_ext) + FA3 on the far field
InklingAttnFused.BIAS_MODE = "mat"    # dense bf16 bias instead of the in-tile dot + gather
InklingAttnFused.BIAS_MODE = "hyb"    # in-tile bias forward, dense d_rel_logits in the backward (no atomics)
```

- **`SPLIT_FAR` (exact far-field split, for full-attention layers or windows wider than `rel_ext`).** The rel-lag
  bias is zero at lags ≥ `rel_ext`, so a full layer is the sum of two plain problems.
  - The **band**: this kernel run as a sliding window of width `rel_ext`, with the bias and the sinks. Only tiles
    inside the band are visited.
  - The **far field**: lags ≥ `rel_ext`, with no bias. Shifting the queries by `rel_ext` turns it into an ordinary
    causal varlen problem (`cu_seqlens` per doc, length `doc_len − rel_ext`). It runs on FA3, through
    `kernels-community/flash-attn3` `_flash_attn_forward` / `_flash_attn_backward`.
  - The two outputs are merged by LSE. Both backwards receive the merged out/lse, so each returns its exact share of
    the gradient.
  - Sliding layers with `window == rel_ext` (the Inkling 2 Mini case) are unchanged.
  - Without FA3 (CPU, fp32, head dim 16) it falls back to a dense torch reference, which is only meant for tests.
    Set `FAR_BACKEND = "fa3"` to raise instead of falling back.
- **`BIAS_MODE = "mat"`.**
  - The kernels read the same dense bf16 `[N, H, rel_ext]` bias that the stock kernel builds.
  - They write `d_rel_logits` densely, without atomics. `d_rel_states` and `d_rel_proj` are then two matmuls.
  - This costs 2 × N·H·rel_ext extra bytes per call. In exchange there is no `tl.gather`, so it might allow the BM ≥ 64
    (wgmma) backward tiles that fail to compile in tile mode. Job 3 probes this.
- **`BIAS_MODE = "hyb"`.** This is a hybrid: the forward and dkv kernels keep the in-tile bias (no dense bias read),
  but the dq kernel stores `ds` straight into a dense `[N, H, rel_ext]` `d_rel_logits`. That removes the inverse
  gather and the 64-slot atomic adds, which I suspect are the tile-mode backward bottleneck. `d_rel_states` and
  `d_rel_proj` then come from two matmuls, as in mat mode. CPU-exact (≤ 6.5e-7, with and without the split). In the
  offline sm_90 compile, 32×64 with 8 warps spills 0 / 24 B (dq / dkv). H100 timing is in sr-72 job 4.
- **Bounds cache (from sr-58, d5f9820d).** The block bounds and the far-field index are cached per
  (doc_start, doc_end) pair, keyed by tensor identity and `_version`. All layers of a step reuse them, so the two
  host syncs in the split happen once per step instead of once per full layer.
- `test_equiv.py` takes `EQUIV_SPLIT=1` and `EQUIV_BIAS=mat|hyb`. On CUDA it adds head-dim-64 bf16 cases, where the far
  field really runs on FA3.
  - CPU (`TRITON_INTERPRET=1`, fp32, torch far field): worst relative error ≤ 6.5e-7 for every split/mat
    combination.
  - The mat-mode tile pairs 128×64/32×32 also pass.
- `bench_e2e.py` takes `E2E_SPLIT=1`, `E2E_BIAS=mat|hyb` and `E2E_PASSES` (1 = the 1-pass trunk). `bench_attn.py` with `BENCH_PART=split` benchmarks both modes,
  the mat tile variants, and a rel16 probe (`rel_ext` 16) that measures the cost of the band bias itself.

## Near + DCT bias (`inkling_attn_fourier.py`): an opt-in, different model that runs most of the band on FA3

On the 1-pass trunk, attention is roughly 45% of the step (my estimate from KERNELS.md / nanotb/364: 623 ms vs
259 ms for plain Qwen3). The band kernel is what keeps it off FA3. This module keeps the same call signature
(a drop-in for `_InklingTritonAttn.apply`) but changes the bias model:

- **Near (lag < `NEAR`, default 64).** `P[:NEAR]` is used exactly, with the sinks, via the band kernel above. That is
  about 2 tiles per q block instead of 16.
- **Mid (`NEAR` ≤ lag < `rel_ext`).** `P[NEAR:]` is projected onto the first `NFREQ` (default 32) DCT-II
  functions of the lag, `cos(πj(l+½)/L)`. The condition number is 1.41.
  - Because cos(tq − tk) = cos tq cos tk + sin tq sin tk, the projected bias is an inner product of 2·NFREQ extra q/k
    dims: q_e = [a cos tq, a sin tq]·√hd, k_e = [cos tk, sin tk], with a = r·Cᵀ and C = B⁺·P_mid.
  - Angles are computed in fp64, mod 2π.
  - The mid part is then one FA3 varlen call on the queries shifted by `NEAR`, with head dim 64 + 64 = 128 and v
    zero-padded.
- **Far (lag ≥ `rel_ext`, full layers).** Plain FA3, as in `SPLIT_FAR`.
- The parts are merged by LSE.
- The parameter `rel_proj.weight`, its init and its optimizer are unchanged. Only the forward sees the projection, and
  the gradient is projected back. `NEAR ≥ rel_ext` gives the stock model.

How lossy the projection is, as the relative L2 residual of P[64:1024] at NFREQ=32 for example profile shapes:
exp(−l/64) 3.8%, exp(−l/256) 0.5%, 1/(l+64) 2.6%, log 0.1%, a bump at 300 0.7%. The model can also adapt to the
basis during training. Because this is a different model, **only a dev-BPB A/B at equal time decides whether it is
better**. Matching loss is not the criterion.

```python
import inkling_attn_fourier as IAQ
IAQ.FourierCfg.NEAR, IAQ.FourierCfg.NFREQ = 64, 32
model._InklingTritonAttn = type("A", (), {"apply": staticmethod(IAQ.inkling_attn_fourier)})
# use the same swap in the scored model.py, so training and scoring see the same model
```

- **Exactness.** `test_fourier.py` compares against `inkling_ref.inkling_attn_ref` run on `projected_rel_proj(P)`,
  checking the output and all six gradients.
  - CPU (`TRITON_INTERPRET=1`, fp32): **PASS**, worst relative error ≤ 1.07e-6 over 4 cases (multi-doc, sliding and
    full, NEAR 32/40/64, NFREQ 8/16).
  - CUDA cases (bf16, hd 64, rel_ext 1024, FA3) pass if the error is ≤ 3× the stock bf16 kernel's error + 1e-3.
    These run in sr-72 job 4.
- **Speed.** `bench_attn.py BENCH_PART=fourier` and `bench_e2e.py E2E_ATTN=fourier` (with `E2E_NEAR`, `E2E_NFREQ`)
  run in sr-72 job 4. Results are pending.

## Equivalence

- `test_equiv.py` checks against `inkling_ref.inkling_attn_ref`, the exact fp32 PyTorch reference: output plus all
  six gradients. It covers sliding and full attention, several docs per window, a doc longer than `rel_ext`,
  N not a multiple of 64, and GQA 4:2.
- **CPU, `TRITON_INTERPRET=1`, fp32: worst relative error 6.9e-7 over 4 cases × 7 tensors.**
- bf16 can't be tested on CPU: the Triton 3.6 interpreter gets bf16 `tl.dot` wrong with numpy 2.5 (error 2.7e10 on
  a 16×16 product). The bf16 check against the reference Triton kernel runs on H100 inside the benchmark (next item).
- The test patches `int` inside the interpreter so that runtime loop bounds work under numpy ≥ 2.5.

### Equal steps (`test_train_equiv.py`)

The test trains a tiny Inkling 2 Mini three times from the same init on the same batches, using Adam at lr 3e-3:

- **ref**: the reference attention.
- **fused**: attention swapped for `inkling_attn_fused`, monkeypatched in place of the reference.
- **jitter**: a noise-floor control, the reference with a 1e-6 relative perturbation of its fp32 output before the
  bf16 cast.

The tiny model has 6 layers (2 loop passes), D = 64, H4/KV2, hd 16, window 96, rel 64, 2×256 tokens and 5 docs.
Its bf16 activations amplify rounding noise, so fused is compared with the jitter control rather than with zero.

CPU (`TRITON_INTERPRET=1`, fp32 kernels, bf16 model), 6 steps:

| step | ref | fused | jitter |
|---|---|---|---|
| 0 | 6.874503 | 6.874611 | 6.874569 |
| 1 | 6.801787 | 6.799135 | 6.802487 |
| 3 | 6.768521 | 6.745161 | 6.769206 |
| 5 | 6.859553 | 6.809741 | 6.783781 |

| vs ref | max relative loss gap | step-0 grad cosine | step-0 grad relative error |
|---|---|---|---|
| fused | 7.3e-3 | 0.999738 | 2.77e-2 |
| jitter (noise floor) | 1.1e-2 | 0.999734 | 2.79e-2 |

The fused kernel stays within the bf16 rounding noise floor. The GPU version (20 steps, against the exact fp32
reference) runs in sr-72's job 2.

## Speed (H100 80GB, job 1 of sr-72/a-kvsconv-transplant)

`bench_attn.py`: forward + backward of one attention call, bf16, N = 65,536 tokens (two 32K windows), window 1024,
rel_ext 1024, median ms. "Extra GB" is peak memory above the inputs.

| case | stock ms / extra GB | fused ms / extra GB | speedup | FA3 ms (no bias, no sinks) |
|---|---|---|---|---|
| H12/KV4 sliding, 1 doc per window | 57.2 / 6.38 | 30.7 / 0.66 | 1.86x | 2.31 |
| H12/KV4 sliding, 4 docs | 55.9 | 29.3 | 1.91x | 2.15 |
| H12/KV4 full, 4 docs | 75.3 | 57.7 | 1.31x | 5.55 |
| H12/KV4 full, 1 doc | 169.8 | 176.4 | 0.96x | 21.2 |
| H16/KV16 sliding, 4 docs | 78.3 | 38.6 | 2.03x | — |
| H16/KV16 full, 4 docs | 98.1 | 76.1 | 1.29x | — |

- Inkling 2 Mini has 5 of 6 layers sliding, so the sliding rows dominate.
- Forward alone, fused is slower than stock (sliding 4.5 → 6.4 ms). The gain is all in the backward, which no
  longer writes and reads the fp32 `[N, H, rel_ext]` gradient.
- Tile sweep (H12/KV4, 4 docs, same tile for fwd and bwd): 32×32 with 4 warps gives 24.6 ms sliding and 56.4 ms full,
  against 29.9 / 59.0 for 32×64 with 8 warps.
- bf16 fused vs the stock Triton kernel: largest relative error 6.3e-3 over output and all six gradients.
- FlexAttention with only the sliding mask: 4.0 ms. With the rel bias and sinks as `score_mod`: 33–336 ms.

The whole training step matters more than the attention call. `bench_e2e.py` trains Inkling 2 Mini (stock config
and D = 1024) for 12 steps with stock and then fused attention in A B A B order and prints the step time and
the loss gap. `test_train_equiv.py` on GPU now compares stock and fused each against the exact fp32 reference
(`inkling_attn_ref`), because bf16 rounding erases the 1e-6 jitter control. Both run in sr-72's job 2.

Builds-on: /opt/start/arch/inkling_2_mini (owner).
