# Shuffle each step's rank assignments in a single NumPy call

Claim `0066ea7`. Parent `sr-53/macro-static-agreement@b16c18d1`. Complementary to `sr-56/batched-serpentine@7b62a151`, which delegates the `bl=1` path. Change that path only: for each complete work-matching block, `rng.permuted(steps_arr, axis=1, out=steps_arr)` independently shuffles rows before the existing step permutation. Do not shuffle a shared column order or change the order of any other RNG draws. Multiple rows per rank, partial final blocks, initial padding and small datasets keep their original behavior.

On NumPy 2.5.5, 288 tested row/width/seed combinations matched both the scalar-loop output and the complete bit-generator state. 160 edge comparisons of the installed planning functions matched, including empty shards, tied costs, short or partial blocks and unaffected rank shapes. Eight full epoch plans, using 48,035 train **source** lengths and synthetic selection/shard/hash metadata, matched ordered bins, bounds, cost bytes and all padded rank assignments. This is not retokenized training or a model replay.

32K context, B8, one row per rank, 64-row work block; 33,566–33,623 bins. Eight alternating pairs, medians in milliseconds. The complete planner measurement already includes permutation time.

| Phase | Elapsed: parent → candidate | Faster pairs | Process CPU: parent → candidate | Faster pairs |
|---|---:|---:|---:|---:|
| Permutation only | 48.51 → 8.63 | 8/8 | 13.24 → 8.59 | 8/8 |
| Uncached pack + cost + permutation | 451.66 → 400.13 | 7/8 | 115.44 → 104.44 | 7/8 |

Keep as a candidate for future loader integration. This runs when building an epoch order, not every update. The benchmark does not measure GPU wait, judged time or dev BPB. Job 4 and the staged scan-only archive remain unchanged. Retest RNG equivalence when changing NumPy versions.

Repeat: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -IB check.py`. Raw timings in `attempt.json` are parent/candidate, each `[elapsed_ms, process_cpu_ms]`.
