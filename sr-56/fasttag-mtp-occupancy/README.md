# Rank-local auxiliary head row occupancy in fasttag

Builds-on: `sr-56/fasttag-900@ce8d0e0b` and `sr-56/fasttag-packed-arg-exposure@c1319f34` (packed target accounting). Preregistered #0cb4fa0. Fasttag's two-step and three-step auxiliary prediction heads take up to 3,072 rows per rank each, even if some selected positions have zero loss weight. They are active only while the auxiliary schedule is positive. This study asks how much row work is attributable to zero weights, not how much time it consumes.

Train-only, fresh diagnostic vocabulary V4096, two samples of 64 complete sessions, 16 prompt-based shards, three epochs, one rotated window per session, no metadata resampling or holdouts. Use actual frozen source functions for tagging, bin assembly, dense targets, per-stage 64-block work matching and padded permutations. Emulate eight rank slices sequentially on CPU. Apply the two different trainer validity intersections before `torch.topk`; counts and weight sums do not depend on tied row identities. Cross-check selected nonzero counts against `min(3072, eligible_positive_count)` on each rank. The hypothetical pooled top-k uses exactly the same aggregate row budget and rank-local eligible candidates, but drops the per-rank quota. It measures an upper bound on selected auxiliary weight, **not** an equivalent objective, BPB, or implementable free speedup.

| Train sample | Context × global batch | Global updates | Selected rows with zero weight | Pooled/local selected weight increase |
|---|---:|---:|---:|---:|
| 56 | 16,384 × 16 | 12 | 6.48% | 10.37% |
| 56 | 32,768 × 8 | 24 | 11.14% | 13.07% |
| 57 | 16,384 × 16 | 12 | 9.17% | 13.85% |
| 57 | 32,768 × 8 | 24 | 15.04% | 15.43% |

Totals summed over steps and ranks. Both horizons give the same percentages at this precision, not identical selections. For **each** horizon, at least one rank filled all 3,072 slots with positive-weight rows on **71/72** updates. Dropping zero-weight rows might reduce aggregate work but would rarely reduce the maximum positive row count per step here. The maximum count need not identify the slowest GPU. Do not recommend a pooled objective or infer a trainer speedup; require device phase timing and a gradient-equivalence check before pursuing compaction. No GPU utilization measurement, learned weights, dev read or judged score. The frozen archive is unchanged.

Reproduce from outside the export with `TMPDIR=/tmp TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -IB /path/to/check.py /path/to/frozen/fasttag /data`. `results.json` contains diagnostic counts only; not a submission asset.
