# Static loader input assembly directly into the acquired slot

Claim `beba4d9`. Baseline `sr-54/static-scan-replay@e0dcf480`. Transfer the input-write strategy from `sr-56/sr26-slot-assembly@11fa3964`, **not its label rule**: in this trainer, only when `orphan_damp` is true, relabel 7s in the eligible portion before the absolute `orphan_prefix` within the segment. The relabel count is bounded by `orphan_prefix - sf`, not `orphan_prefix`. Each acquired ID slot and the two producer-private scratch rows are filled without first allocating three temporary rows. Parent dense target writes, slot queue/event ownership, pack, scorer and GPU transfers are unchanged. Not stacked on the boundary-scalar experiment.

960 poisoned-output row cases matched, including suppressed spans, negative session IDs, both damping flags, prefix below/equal/above suppression, and tail EOS padding. Fit V4096 from scratch on train and applied the static preparation worker to 96 evenly spaced whole train sessions: **5,252,467** token/category positions, category 7 present. With actual packed bins and the standard rotating one-window schedule, every consumer output field matched across 96 rank-local batches per context (rank slices 0 and 7, epoch rollover and ring reuse). No GPU or dev reads. No trained artifacts distributed.

Separate six paired, alternating-order, unpaced CPU trials per context, 48 batches per drain, global B16, world size simulated by rank slicing, two rows per local batch. Underlying docs/hashes/labels real, selection all docs and single synthetic shard. Times include producer start, epoch rollover and CPU tensor clones, not initial fit/pack/allocation or thread shutdown. Ready-get is the **sum** of elapsed `q.get` calls in `next`, part of total elapsed (not added); it includes scheduling and is not GPU idle. No consumer hash inside timing.

| T | Median elapsed ms (parent → direct) | Process CPU ms | Ready-get ms | Lower pairs (wall / CPU / ready-get) |
|---:|---:|---:|---:|---:|
| 16,384 | 1050.4 → 872.6 | 42.4 → 37.5 | 788.4 → 709.2 | 5/6, 6/6, 4/6 |
| 32,768 | 1847.3 → 1541.9 | 86.1 → 70.2 | 1415.2 → 1318.8 | 5/6, 6/6, 5/6 |

The CPU saving transfers to these train bins. The large elapsed/CPU discrepancy on a shared host is a reason **not** to extrapolate queue waits to H100 step time. Native training with a paced GPU consumer is the next timing gate. No changed official recipe or dev BPB claim.

Repeat: `CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 python3 -IB /path/to/check.py`. `attempt.json` records all paired measurements in seconds.
