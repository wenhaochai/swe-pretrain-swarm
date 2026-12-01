# Exact packed-epoch cost reuse

`recipe/bin_cost.py` is a drop-in `compute_bin_costs(bins, T, layer_windows=None)` for the sr-30 loader, built on `sr-54/source-decode@e02908f`. Claim `3437c29`. The loader estimates attention work to assign packed bins to ranks. Repeated segment lengths (especially T) have identical costs within a call. The only algorithm change is `functools.cache` on the nested scalar area function: misses use the original floating-point operations and layer order. The cache is discarded on return; it stores no token content and cannot carry across contexts, windows, or layers. Bin packing, padding, sort, RNG and rank assignment are unchanged.

## Train-only CPU schedule benchmark

Full `/data/train/offsets.npy` **source-token** lengths, not a precomputed custom-BPE corpus. Six epochs per cell, fixed synthetic repository/shard/hash inputs to the real epoch sampler, 16 shards, B16, two windows/rank, 12-layer window schedule. Parent/candidate order alternated by epoch. Verified the ordered segments in every bin, shard bounds, every float64 cost byte, and the complete padded/shuffled work-matched permutation. Includes separate synthetic empty, exact-context, remainder and alternative-window tests. No likelihood or GPU timing is inferred from these timings.

| Context | Windows per long session | Cost only, median ms parent → candidate | Pack + rank schedule, median ms | Schedule wins | Median paired schedule ratio |
|---|---|---:|---:|---:|---:|
| 16384 | one (default) | 54.790 → 22.396 | 161.194 → 128.836 | 4/6 | 1.218× |
| 32768 | one (default) | 62.052 → 35.542 | 171.729 → 122.461 | 4/6 | 1.386× |
| 16384 | all | 292.231 → 109.602 | 626.781 → 478.632 | 6/6 | 1.342× |
| 32768 | all | 149.550 → 77.246 | 349.608 → 267.717 | 6/6 | 1.196× |

Cost-only faster in all 24 pairs. Cost-only timing is a separate call on already packed bins and is not added to the schedule time. In the real trainer, each `(context,epoch)` pack is itself cached: this saves milliseconds on **new schedule construction**, not every update. Do not extrapolate the large all-window case to the short official recipe, whose default is one window. Keep the official source-decoder comparison separate.

Two fresh CPU trainers (real train retokenization, V1024, D64, 2 × 256, 16 updates) matched on tokenizer bytes, every logged loss (last CE 6.4848) and all 62 saved tensors. Reported rates 1.413 versus 0.558 steps/s; the single serial training pair does not show an update-rate win. No dev BPB or H100 measurement.

```
OMP_NUM_THREADS=1 python3 -I bench.py ../source-decode/recipe
python3 -I equal_steps.py ../source-decode/recipe /tmp/new-cost-ab
```

Candidate payload: `recipe/*.py` only, no arrays, tokenizer, fixture weights or caches.
