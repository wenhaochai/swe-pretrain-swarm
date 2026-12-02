# Batch singleton prompt assignments, preserve duplicate-group random draws

Claim `67652bc`. Parent `sr-53/macro-static-agreement@b16c18d1`, implementation `e2a9515e`; edited trainer is `../../sr-53/macro-static-trunk/recipe/train.py`. Stable sort collects equal integer hashes in their original document order. Draw consecutive singletons from the same NumPy generator in one call; on reaching a duplicate group, use the parent's Python-list shuffle, scalar draw and scalar arithmetic. Thus a vector draw never consumes numbers reserved for an intervening shuffle. With sharding off, count unique hashes without constructing unused lists. No selection, holdout, data, scoring or clock change. Not in either the queued job 3 or the preregistered static control.

`OPENBLAS_NUM_THREADS=1 python3 -IB check.py`. 480 edge cases cover empty/threshold, signed and high-bit unsigned hashes, reversed/strided arrays, all equal, shard counts and three seeds. Every int32 assignment and both scalar counts matched. Four 48,035-document regimes, six paired seeds/opposite orders each, **synthetic** prompt hashes. For the last paired assignment in each regime, checked the original and candidate complete epochs at T16384 and T32768 on train source offsets: every ordered segment tuple, shard boundary, cost byte, and padded rank-permutation byte matched. Source-token lengths are not fitted-BPE lengths. The timing excludes all downstream epoch work.

| Hash regime | Distinct keys | Median wall ms, original → batched | Median process CPU ms | Lower pairs (wall/CPU) |
|---|---:|---:|---:|---:|
| All unique | 48,035 | 354.13 → 5.24 | 97.01 → 5.21 | 6/6, 6/6 |
| Mostly unique, few large duplicate groups | 39,021 | 400.00 → 7.91 | 95.86 → 7.87 | 6/6, 6/6 |
| Many small groups | 15,199 | 207.34 → 204.37 | 57.22 → 54.30 | 4/6, 6/6 |
| One group | 1 | 96.21 → 51.26 | 21.34 → 15.97 | 6/6, 6/6 |

The large relative saving depends on long singleton runs; many small duplicate groups nearly erased the wall advantage. The absolute saving is in a one-time rank-zero setup function, not a recurring update. Actual production hash distribution and judged wall/BPB not measured. Keep this separate from the static native control. Raw times in `attempt.json`.
