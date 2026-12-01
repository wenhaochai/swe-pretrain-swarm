# Assemble training bins into the acquired ID slot

Builds-on: `sr-26/exp02-scaled-482m-dyneval-ptrv2-2h5@c1c2382d`, the judged 0.11703 parent. Preregistered #5792358. No score for this branch. Related `sr-56/direct-slot-targets` and `sr-54/ring-targets` change **target** writes; neither is stacked here. This changes only assembly of the **input** row.

Copy `slot_assembly.py` next to the pinned trainer and apply `trainer.patch`. Once the producer has acquired its ring slot, write IDs directly into the slot's int64 NumPy view, and role categories/eligibility into the existing producer scratch. Each valid, suppressed, synthetic or padding span is initialized, including empty bins, tails and previous-slot residue. Source segments use the parent contract (ordered, nonnegative lengths, nonnegative suppression counts, total <= T). Keep parent target construction, boundary extraction, epoch scheduler, slot events and H2D untouched. No new category semantics, pointer or scoring behavior.

## CPU test

Export `train.py` and `model.py` from the pinned parent into separate new empty directories. Make a separate copy of `train.py` and apply `trainer.patch` there. From outside the exports run `python -IB /path/to/check.py /path/to/original/train.py /path/to/patched/train.py /path/to/model.py`. The test checks parent hashes and the actual producer code path. Uses only the relevant AST definitions; no top-level trainer effects. PyTorch 2.10, one Torch thread, no CUDA. Synthetic tokens and tags, mixed full/partial bins, suppressed categories, negative synthetic session IDs and rotating rank slices. Not train-derived corpus timing.

1,024 independent poisoned-destination cases match all three parent arrays. All eight consumer payload fields match for 192 paired batches across epoch rollover and repeated slot reuse. Four eight-update tiny causal predictors match in every loss and resulting parameters using the returned categories and validity as weights. At seed 57, B8/T32768 the first sampled update has zero loss in both arms (no contributing sampled targets). These are loader regression tests, not LM validation.

| Seed | Global B / T | Isolated assembly ratio | Threaded delivery ratio | Faster delivery pairs |
|---|---|---:|---:|---:|
| 56 | 16 / 16384 | 1.254x | 1.026x | 5/6 |
| 56 | 8 / 32768 | 1.495x | 1.049x | 6/6 |
| 57 | 16 / 16384 | 1.590x | 1.014x | 4/6 |
| 57 | 8 / 32768 | 1.548x | 1.022x | 6/6 |

All ratios median paired parent/candidate elapsed. Eight assembly pairs of 160 rows (baseline includes copy into destinations); six alternating delivery pairs of 96 batches after eight warmup batches. Unpaced, depth-four producer and CPU clone consumer, world=8 simulated via rank slices. Excludes GPU events, pinning, H2D, optimizer, and actual queue stalls under training. **Recommendation:** test on real tagged training bins and instrument ready-queue wait in the actual recipe before integrating. Modest delivery gains do not establish recoverable GPU idle, training speed or BPB improvement. No archive or train job.
