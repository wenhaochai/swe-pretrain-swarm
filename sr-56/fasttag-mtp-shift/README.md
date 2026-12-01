# Reuse the dense two-step candidate weights before three-step top-k

Builds-on: `sr-56/fasttag-900@ce8d0e0b` and `sr-56/fasttag-mtp-occupancy@c2f1b69d`. Preregistered #ffb32ee. For first-horizon candidates `u[i] = weight[cat[i+1]] * (v[i] & v[i+1])`, the next horizon's candidates are `u[i+1] * v[i]` (finite nonnegative weights, Boolean validity). Reuse the entire dense candidate vector, **not** the first top-k values or indices. Both top-k calls keep their original inputs' lengths, order, cap and tie semantics. Keep the original path when only the three-step objective is active. No parameter, persistent table or change in objective.

Harness extracts the actual selector block from each hash-pinned trainer. Both ordered index vectors, selected weights and denominator sums matched on 508 small fixtures (all validity patterns for N=0..6, all four horizon activation combinations, K3) and 70 packed train-derived inputs (K3072). Two independent samples of 24 train sessions; a fresh V4096 tokenizer shared across arms, actual tagging, rotated epoch-1 packing and dense targets. CPU only. Inputs have one or two packed 32K rows: 32K local length is relevant to the frozen active stages; 64K with both heads on is a stress fixture, not a claim about stage 3 which disables the auxiliary schedule.

| Sample | Local positions | Distinct inputs | Median paired original/reuse wall | Faster pairs |
|---|---:|---:|---:|---:|
| 56 | 32768 | 24 | 1.228× | 8/12 |
| 57 | 32768 | 23 | 1.155× | 9/12 |
| 56 | 65536 | 12 | 1.114× | 7/12 |
| 57 | 65536 | 11 | 1.076× | 7/12 |

One thread, two warm-up pairs, twelve measured pairs with alternating arm order. Each time covers the selector across all inputs of that sample/length, including both top-k calls and local sums, not corpus preparation, distributed reduction, the auxiliary adapter, or a complete update. CPU timings noisy (e.g. 64K sample 57 ratio of arm medians favors original despite median paired ratio favoring reuse). Candidate for a full-step profile, not a reason to alter frozen fasttag. No dev, GPU speed or BPB measurement.

Reproduce from a neutral directory, `o` frozen source and `d` this directory (absolute paths):
```sh
a=$(mktemp -d /tmp/shift.XXXXXX); cp "$o/train.py" "$a/train.py"; git -C "$a" apply "$d/train.patch"
TMPDIR=/tmp NANOTB_ROOT=/task OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 python -IB "$d/check.py" "$o" "$a/train.py" /data
```
