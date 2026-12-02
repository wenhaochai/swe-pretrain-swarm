# Scan-only loader across all eight logical ranks and three stage handoffs

Issue `a221d19`. Exact source recipes underlying official job 4 (`b16c18d1`) and the staged position scan (`e0dcf480`, packed by `static-scan-900@4c6a32cf`). Independently import the model modules before each trainer so the two `StageLoader` classes use different position implementations. No trainer changes or changed official bytes.

Fresh train-only V4096 fit, 96 evenly spaced complete sessions, 5,223,087 fitted token/category positions. Share the fixed encoded arrays, real prompt shard assignments and session hashes across arms. A deterministic synthetic epoch mask changes threshold at the first stage boundary and its cached plans are cleared; this exercises changed plan lengths, **not** the async metadata scanner or production selection statistics. Stop each stage after crossing an epoch boundary with another batch consumed. Pass the consumer's `(epoch, fraction)` to the next loader exactly as the trainer does. Preloaded items may be discarded at stop and are not counted.

| Stage (context × global batch) | Starting bins / padded bin slots added | Starting step / epoch steps | Consumed batches per rank | Consumer cursor after stage |
|---|---:|---:|---:|---|
| 16384 × 16 | 88 / 8 | 0 / 6 | 7 | epoch 1, 1/6 |
| 32768 × 8 | 66 / 6 | 2 / 9 | 8 | epoch 2, 1/9 |
| 32768 × 16 | 67 / 13 | 1 / 5 | 5 | epoch 3, 1/5 |

All eight logical ranks replayed serially on CPU. All eight returned fields matched (including shape, dtype and byte digest of tensor contents) in all **160 rank-local batches per arm**. Consumer cursors and per-stage valid-label totals matched, including the rank-local batch size changes 2 → 1 → 2. This verifies handoff equivalence for this fixture; it is not 160 optimizer steps, distributed execution, a performance measurement or dev evaluation. No change to the dispatch gate on job 4.

Repeat: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES='' python3 -IB check.py`. Only aggregate counts and source are published.
