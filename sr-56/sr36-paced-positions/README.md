# Do direct position writes reduce consumer wait on train-derived bins?

Preregistered #9ac30b9. Control sr-36/exp04-k2-wide497-deep495-3xswiglu-ttt-ptr-rc-6h@dc08623b (auto/162); candidate sr-56/sr36-slot-positions@bce2a427 unchanged. Harness adapted from sr-56/tagged-slot-delivery@98730535; sr-54/ring-targets for the whole-session fixture. This is a diagnostic branch, not a training archive.

Fit a fresh diagnostic V4096 tokenizer with sr-56/fasttag-900@ce8d0e0b; tokenize/tag 96 regularly spaced whole train sessions, 5,445,642 tokens. One shard, rotating bins, 128 warmup prefix, depth-four ring. Actual sr-36 loader with CPU clone consumer; not either full ensemble member, production vocabulary or H100. Temporary data and fitted tokenizer not published. Verified ordered batch digests (all eight fields, 64 per rank/shape, ranks 0/7 simulated independently, 256 paired batches total), crossed epoch boundary each run. Four eight-update AdamW fixtures used sampled positions and keep flags and matched losses/parameters at each step.

| Global B/T | Sleep after delivery | Wall ratio | Faster / 6 | Wall saving ms/batch | Ready-get saving ms/batch |
|---|---|---:|---:|---:|---:|
|16/16384|none|1.387×|6|1.475|1.352|
|16/16384|2 ms|1.079×|4|0.723|0.009|
|8/32768|none|1.069×|5|0.247|0.243|
|8/32768|2 ms|1.118×|5|1.056|−0.001|

Six within-rank/seed paired comparisons per cell, alternating order, eight warmup then 64 measured batches. Wall ratio is median parent/candidate; savings are separately computed medians of paired parent minus candidate. Sleeps count in wall. Ordered digests and optimizer replays are outside timing. In the unpaced case, wall and get savings track one another; under pacing the measured ready-get difference is near zero at both shapes even though the wall medians favor the candidate. Do not attribute the remaining wall difference to the queue or assume it is recoverable GPU time. Profile actual consumer waits and step times before promotion.

Reproduce: export pinned parent train.py/model.py and a second copy of train.py into separate fresh directories. Apply `git -C "$alt" apply /absolute/path/to/trainer.patch` from bce2a427 to the second copy. From outside the exports run:

```sh
TMPDIR=/tmp RAYON_NUM_THREADS=2 OMP_NUM_THREADS=1 python -IB /path/to/check.py "$fasttag_source" "$slot_experiment_dir" "$base/train.py" "$alt/train.py" "$base/model.py" "$sr26_stage_waits/ready_wait.py" /data
```

Slot experiment directory contains the bce2a427 helper and check.py; probe from sr-56/sr26-stage-waits@9172d8a3. Source SHA checks for parent trainer/model, patched trainer and producer call-site guard before test. JSON includes raw timings (seconds), ready-get counters, and verification losses. No dev read, scored BPB, or training submission.
