# Normalize detached teacher embeddings once per distinct ID

Builds-on: `sr-56/fasttag-900@ce8d0e0b` and `sr-56/fasttag-mtp-compact@deee1ca1`. Preregistered #cc912b2. The previous diagnostic found that dropping zero-weight rows changes adapter gradients. Instead, keep every row and its order. Concatenate only the **teacher IDs** needed by both auxiliary heads, get unique IDs and inverse indices, RMS-normalize their detached embedding rows, then gather and split in original order. The hidden-state normalization, CE, selected targets and gradients through the adapter are unchanged by design. No learned weights or state carried between steps. Both heads use the same fixed normalization epsilon.

On CPU the teacher inputs matched at FP32 and BF16 for either horizon alone and both together. All 56 three-arm FP32 adapter updates matched exactly for loss, hidden and adapter gradients, weights and AdamW state, including the first two updates of each run. Complete auxiliary substep includes teacher preprocessing, weighted CPU CE fallback, backward and optimizer, but not top-k selection shared by arms, the trunk, or distributed communication. Synthetic features; K768, D96, output vocabulary 512; separate 4096-row teacher embedding table permits high diversity without a more expensive output matrix. Output targets are teacher stream IDs modulo 512. Not a training corpus, model score or production timing. The secondary comparator is an unchanged copy of the baseline. All six arm orders occur twice in the measured pairs.

| Seed | Teacher support | Median distinct IDs / 2304 requests | Baseline/candidate | Second baseline/candidate | Candidate wins vs second baseline |
|---|---:|---:|---:|---:|---:|
| 56 | 16 | 16 | 1.109× | 1.032× | 6/12 |
| 57 | 16 | 16 | 0.797× | 1.015× | 6/12 |
| 56 | 4096 | 1459.5 | 1.388× | 1.089× | 7/12 |
| 57 | 4096 | 1487.5 | 0.957× | 1.737× | 8/12 |

Median within-step timing ratios. Even at maximum repetition the two baseline comparisons do not show a reproducible advantage. Keep frozen fasttag unchanged. CUDA unique, allocation, gather and actual end-to-end GPU time are unmeasured. `train.patch` records the proposed integration; the diagnostic imports its real helper/adapter and exercises both branches, not the full distributed entry point.

Reproduce with `o` the pinned fasttag source and `d` this directory (absolute paths), outside both exports:
```sh
a=$(mktemp -d /tmp/embednorm.XXXXXX); cp "$o/train.py" "$a/train.py"; git -C "$a" apply "$d/train.patch"
for s in 56 57; do TMPDIR=/tmp NANOTB_ROOT=/task OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -IB "$d/check.py" "$o" "$a/train.py" "$s"; done
```
