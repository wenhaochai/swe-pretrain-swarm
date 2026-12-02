# Per-call segment-area cache

Parent: `sr-53/system-body-stage-guard@fed48c0c3`, based on the sr-53 short-run macro and sr-30 trainer. Prior art: sr-56/batched-serpentine batches permutations; sr-56/bounded-epoch-plans controls the lifetime of whole plans. Neither is included. This branch changes only `compute_bin_costs` in the guarded trainer. Its `_seg_area` cache lives for one cost calculation, keyed by segment length, so different layer windows never share a cache. Repeated full rows and padding pieces reuse the identical scalar calculation; additions stay in the original order. No cache or learned data is shipped.

One CPU process; all source train offsets, not run-fitted macro token lengths; deterministic synthetic shard assignments and session hashes; 16 shards, no resampling, 12 layer windows, global/local batch 16/2. Six permutations of A/A2/B per context/phase (A and A2 are identical). Cost-only reuses epoch-zero bins; full phase repacks a fresh epoch, assigns costs and generates the rank permutation in every arm. Digests of bin lists, boundaries, float64 cost bytes, and permutation bytes compared outside the clock. All matched, including each full epoch 0–5. Also checked 25 constructed context/window configurations with empty bins, exact fits and padding.

| Context | Phase | Mean A / A2 / B (ms) | B faster than both |
|---:|---|---:|---:|
| 16384 | costs | 168.9 / 140.8 / 74.8 | 6/6 |
| 16384 | pack + costs + permutation | 307.8 / 320.7 / 220.2 | 6/6 |
| 32768 | costs | 144.8 / 135.0 / 90.4 | 6/6 |
| 32768 | pack + costs + permutation | 331.8 / 319.0 / 252.6 | 6/6 |

`times.json` contains all raw seconds. The reducer was quicker on these plans, but the absolute complete-phase savings versus A averaged only 79–88 ms per uncached plan. Production can overlap this work. No optimizer-step, judge-wall or BPB result, and not a standalone reason to queue a duplicate short run.

Reproduce from outside both source trees: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -IB /path/to/check.py /path/to/parent/train.py /path/to/candidate/train.py /data/train/offsets.npy`. Source hashes are checked before extracting the four scheduling functions.
