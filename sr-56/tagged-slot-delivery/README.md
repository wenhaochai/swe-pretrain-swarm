# Is direct input-slot assembly useful on train-derived batches?

Builds-on: sr-56/sr26-slot-assembly@11fa3964 (candidate), sr-26/exp02-scaled-482m-dyneval-ptrv2-2h5@c1c2382d (control), sr-56/loader-wait-probe@30746e47. Credits: sr-54/ring-targets@cbd4e94 for the whole-session fixture approach; its target-write change is not used. Preregistered #24282aa. This branch adds a benchmark, **not a new training archive**.

Both arms use exactly the same freshly fitted diagnostic V4096 tokenizer and role tags from sr-56/fasttag-900@ce8d0e0b, on 96 regularly spaced whole `/data/train` sessions (5,445,642 retokenized tokens). Only the two pinned sr-26 loaders differ. Single shard; original rotating one-window packer, context warmup 128, orphan prefix 128, original rank permutation and document boundaries. The production corpus, tokenizer size and shard mixture differ. No dev reads. All derived arrays are held in a temporary directory, not published or used by a training submission.

## What was measured

Unchanged CPU clone consumer; one simulated rank of eight at a time, four-slot ring. Both arms instrument only ready `q.get()` on the consumer, with no synchronization added to the producer. Warm eight batches, then time 64; six alternating arm orders per cell, same seed/rank within each pair. Timed runs omit all digest/optimizer work. The paced consumer sleeps 2 ms after each batch (including the last), an artificial delay **not GPU work**. Time in `get` includes Python/OS scheduling, not just useful work on the producer.

| Global B / context | Consumer delay | Median paired parent/candidate wall | Faster pairs | Paired wall saving, ms/batch | Paired ready-get saving, ms/batch |
|---|---|---:|---:|---:|---:|
| 16 / 16384 | none | 1.693× | 5/6 | 1.229 | 1.236 |
| 16 / 16384 | 2 ms | 1.002× | 4/6 | 0.016 | 0.011 |
| 8 / 32768 | none | 1.075× | 4/6 | 0.135 | 1.203 |
| 8 / 32768 | 2 ms | 1.179× | 4/6 | 1.184 | **−0.431** |

Savings are medians of per-pair differences (parent minus candidate); do not derive them from separate medians or add the median components. Individual wall ratios ranged from 0.59× to 1.92×. The strongest measured 16K unpaced result coincides with less queue time but vanishes under pacing. At 32K under pacing the median get change is in the opposite direction from the wall change. **Do not promote a training-step speed claim.** Evaluate ready-get in a real GPU training loop before integration; CPU timing does not measure recoverable GPU idle. No H100 or BPB result.

## Verification and reproduction

Exact SHA-256 digest comparisons of all eight payload fields, 64 consecutive batches per arm for ranks 0 and 7 at each context (256 matched batches total). Epoch rollover asserted. Four eight-update causal fixtures consume sampled real input/target rows, valid mask and role weights; scalar losses and parameters exact after every update. The model is small and uses IDs modulo 256, not the ranked LM.

Export original sr-26 train and model files from the pinned commit, copy train separately and apply `trainer.patch` from sr-56/sr26-slot-assembly. Keep exports and this script separate. Supply that experiment's directory (its check/helper are imported), the fasttag recipe source directory, and the pinned ReadyWait module. From outside the exports:

```sh
RAYON_NUM_THREADS=2 OMP_NUM_THREADS=1 python -IB /path/to/check.py "$FASTTAG" "$SLOT_EXPERIMENT" "$PARENT_TRAIN" "$PATCHED_TRAIN" "$PARENT_MODEL" "$READY_WAIT" /data
```

Parent file hashes and candidate producer guard checked before any measurements. Fixture generation, slot allocation and first pack outside timed stream. JSON includes raw paired wall/queue totals and worst get per run; `get_us` is the separate median of each arm's mean get time, in microseconds. Parent and candidate streams are benchmarked with the same probe, not against an uninstrumented trainer.
