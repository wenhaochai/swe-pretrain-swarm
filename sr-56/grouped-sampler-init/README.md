# Group the per-rank sampler once, without changing the epoch draws

Builds-on: `sr-26/exp02-scaled-482m-dyneval-ptrv2-2h5@c1c2382d` (the 0.11703 belongs to that parent). Preregistered #334a9b5. CPU diagnostic only. To use, copy `grouped_sampler.py` next to the trainer and, immediately after defining `GoldenEpochResampler`, set `from grouped_sampler import grouped_sampler` and `GoldenEpochResampler = grouped_sampler(GoldenEpochResampler)`. Nothing else should change. No archive was built.

The parent initializes this object independently on every rank after the plan broadcast, then uses its mask on uncached schedule builds. Replace the Python per-session lists/sorts with one lexicographic order on repository, descending probability, and session index. Keep only the first eligible >=0.999 item per group as unconditional; skip it in the per-group float64 cumulative probability. Draw an offset for *every* nonempty repository, including those with no remaining items. Never approximate group cumulative sums by subtracting from a global sum. The parent's `sample_mask` is inherited unchanged. Assumes parent's one-dimensional float probability, integer repository ID and integer holdout index inputs.

## Scope and checks

`check.py` reads only `/data/train/offsets.npy` and the SHA-pinned trainer; repository IDs, inclusion probabilities, holdouts and shard IDs are synthetic. No dev data, metadata cache or weights. 512 random edge cases (including empty/all-excluded, ties, signed repository IDs, invalid/zero probabilities, float32/float64). All five arrays match byte for byte plus eight epoch masks per case. Full-size verification: 48,035 source offsets, two repository mixtures, three epochs each; all packed segments, bounds, float64 costs and rank permutations match. Six paired eight-update tiny AdamW runs using deterministic synthetic tokens keyed by the resulting offsets match every loss and final parameter digest. Not the production LM or production retokenized lengths.

| Synthetic repo pool | Init + 8 masks | Init + first uncached pack, costs and permutation | Median paired saving, latter |
|---:|---:|---:|---:|
| 64 | 8.638× (7/8) | 1.440× (7/8) | 40.7 ms |
| 3,244 | 2.848× (8/8) | 1.964× (7/8) | 118.8 ms |

Ratios are medians of paired parent/candidate wall, with order alternated; wins in parentheses. Each first-plan pair uses the same epoch and T=16384, global B=16, 8 shards; no schedule caching. Eight masks without a pack is a separate diagnostic, not the production call pattern. Raw pairs are in `results.json`. **This is a one-time constructor saving, not a per-step or per-epoch optimization**: after initialization the reference and candidate execute the same mask code. Do not sum savings over parallel ranks. The synthetic mixtures, single process and host scheduling limit predictions for the production launch. Optional lightweight setup change; do not displace a GPU screen for this alone.

Reproduce from outside the trainer export: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -IB /path/to/check.py /export/train.py /data/train/offsets.npy`. Helpers are plain source. No setup, full-trainer or BPB measurement on H100.
