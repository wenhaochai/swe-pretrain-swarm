# Bulk rotating train windows for sr-26

Builds-on: `sr-26/exp02-scaled-482m-dyneval-ptrv2-2h5@c1c2382d`, the parent of collector `auto/160.json` (0.11703266, 8649.64 s). This branch does **not** share that score. Preregistered #ccf707b. `sr-54/length-cost` optimized a different operation (caching repeated bin-cost calculations); it is **not** included in either arm here.

Copy `bulk_rotate.py` beside the training script. Immediately after the parent's `build_eval_aligned_bins` definition, add:

```python
from bulk_rotate import bulk_rotating
build_eval_aligned_bins = bulk_rotating(build_eval_aligned_bins)
```

For positive T and the parent's corpus offsets/session indices, the candidate classifies sessions by length with NumPy. For a full bin, choosing `min(window_number * stride, length - T)` gives exactly the original start, including right alignment of the last window. Preserve input order of the full bins, parent sort keys and tie-breaking on short sessions, skipped nonpositive lengths, shard order and context warmup. The all-window case delegates to the parent. No state or precomputed bins persist in the helper; the trainer's own epoch cache is unchanged. Not a change to data selection, architecture, optimizer or scoring.

## Reproduction and results

Export `sr-26/exp02-scaled-482m-dyneval-ptrv2-2h5/train.py` from `c1c2382d` into a fresh empty directory. From outside that directory run `python -IB /path/to/check.py /path/to/export/train.py /data/train`. The test checks the SHA and extracts only the four named schedule functions. No dev data. Source-token offsets from all training sessions, **not** the parent's retokenized arrays; synthetic shard assignments and session hashes, keep-all mask, 16 shards, 12-layer cost schedule, B16 / 2 local bins. Two seeds, epoch 0 warmup then six paired epochs in alternating order per cell, one-window mode.

| Seed | Context | Bin builder, parent/candidate | Pack + cost + permutation, parent/candidate | Schedule wins |
|---|---:|---:|---:|---:|
| 56 | 16384 | 1.641× | 1.221× | 4/6 |
| 56 | 32768 | 1.181× | 1.310× | 6/6 |
| 57 | 16384 | 1.953× | 1.155× | 6/6 |
| 57 | 32768 | 1.829× | 1.121× | 5/6 |

Ratios are median **paired** walls. The unsharded builder and enclosing sharded schedule are separate calls, not additive. Timing varied: at seed 56/T16384 separate median walls were 553 ms parent and 603 ms candidate despite the positive paired ratio. See raw pairs rather than extrapolating one number.

Exact ordered segments, shard bounds, float64 cost bytes and integer permutation bytes in all 28 full schedule pairs. 2,048 additional builder comparisons exercised short/exact/long/tail lengths, arbitrary index order and duplicates, empty input, uint64 hashes, no hashes, fallback and large offsets. For each seed/context, eight AdamW updates on tiny causal token predictors fed from the scheduled source bins matched on losses and parameters after each update. This checks schedule identity; it is not a replay of the 482M model. No scheduler, training-step, H100 or BPB speed claim. The trainer caches by context/epoch, so the measured opportunity is **only on new schedules**. Optional training setup change; do not spend a judged job solely on it. No submission archive.
