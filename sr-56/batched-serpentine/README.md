# Block-batched work-matched rank permutations

Builds-on: `sr-26/exp02-scaled-482m-dyneval-ptrv2-2h5@c1c2382d`. Same permutation algorithm also in `sr-30/exp01-fastsetup-hybrid-multiscale-ptr-900s@73dee159`. Preregistered #a46ab01. No model or sampling-policy change. Copy `batched_serpentine.py` beside the pinned trainer; after defining `build_serpentine_workmatched_perm`, wrap it with `build_serpentine_workmatched_perm = batched_serpentine(build_serpentine_workmatched_perm)` using `from batched_serpentine import batched_serpentine`.

Preserve per-shard permutation, batch padding, stable sorts, serpentine bundle orientation, sum order, per-block jitter and step order. Generate the two random draws sequentially for each original block; batch only the remaining sorts/gathers across at most 64 blocks. Delegate `bl=1` (one row per rank), tiny/ineligible cases; leave partial final blocks untouched. The fixture measures B=16/bl=2, as on applicable stages of an eight-rank run, but only one CPU process is used.

364 valid shape/seed edge comparisons, including empty shards, undersized datasets, tied work costs, irregular tails and rank-local batch sizes up to 16. Full-size fixtures use the entire train source-offset array (not retokenized lengths), synthetic shard assignments/session hashes, no subsampling and the stock packer/costs. All compared permutations matched. Four eight-update AdamW replays for simulated ranks 0 and 7 on each context used short source-token spans (IDs modulo 256) from the chosen bins, with exact loss and final parameter digests. This is not the production network or loss.

| T | Bins at epoch 1 | Perm alone, ratio / wins / ms saved | Uncached pack + cost + perm, ratio / wins / ms saved |
|--:|--:|---|---|
| 16384 | 47,446 | 1.759× / 7 of 8 / 4.99 | 1.138× / 4 of 8 / 3.00 |
| 32768 | 41,985 | 1.689× / 6 of 8 / 4.17 | 1.046× / 4 of 8 / **−23.09** |

Each ratio is the median of paired reference/candidate times; ms is separately the median of paired absolute differences, so signs need not agree with median ratios when there are four wins of eight. Eight alternating-order pairs per cell. Perm-only uses epoch-1 bin costs and varies permutation seed tuple by epoch; full-phase builds both arms' plans afresh for the same epoch. Neither measures overlapping production, accelerator steps or BPB. **Keep the parent:** the ordering helper saved about 4–5 ms on these fixtures, but the containing preparation phase did not win consistently. No reason to change the queued or prepared training recipe.

Reproduce from outside the pinned trainer export: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -IB /path/to/check.py /export/train.py /data/train/offsets.npy /data/train/tokens.bin`. Checks source SHA, extracts only four schedule functions, reads train only. Raw measurements and replay digests in `results.json`; no fitted or token assets published.
