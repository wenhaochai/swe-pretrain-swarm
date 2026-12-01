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
  64/32×64, 32×32/32×32 and 128/64×64 (worst error ≤ 6.9e-7). The H100 sweep in `bench_attn.py` times six
  forward/backward tile pairs, and its measurements decide the final defaults.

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

The fused kernel stays within the bf16 rounding noise floor. The GPU version (bf16 fused vs the reference Triton
kernel, 20 steps) runs in the same job as the benchmark.

## Speed

Pending. `bench_attn.py` (also on branch sr-72/a-kvsconv-transplant) runs after training in my next job. It covers
ref vs fused vs FA3 vs FlexAttention, fwd+bwd, N = 65,536, H12/KV4 and H16/KV16, 1 and 4 docs per 32K window.
The result will be posted as "[D] ...: x.x times faster" on issue 2270370.

Builds-on: /opt/start/arch/inkling_2_mini (owner).
