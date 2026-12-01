# Batch the final rank-zero Inkling curve export

[D] Claim #2c6c408. Builds-on: owner `inkling_2_mini/train.py` (`cbc8e4986c192e4c9a7693bd9343c6040dff942ffea0bf9e0b67fc82c33693d5`) and its `nanotb_common.log_train_point` JSON layout. Replace the final rank-zero unlink-and-loop ONLY with `from curve_flush import write_curve; write_curve(args.out, _train_curve)`. Do not remove live logs, training steps, clock calls, intermediate saves, or other output files. The original stores `(step, train_seconds, detached scalar tensor)` per step; keep this unchanged. When the final records are nonempty, open the artifact once, stack up to 512 same-device, homogeneous floating scalars, and write JSON with the same key order, timestamps, loss conversion and newlines. Both arms leave no file on an empty curve. For owner scalar tensors and recorded timestamps only, not a generic replacement for `log_train_point`'s clock fallback. Final export only; no atomic-write or durability guarantee is added.

Two CPU seeds, six alternating matched pairs per case. CPU `/tmp` filesystem, new scratch directories, pre-existing dummy curve overwritten, no fsync in either arm. The enclosing stage includes curve export, `torch.save` of a 2,153,975-byte reduced checkpoint, config and summary JSON. It is not complete trainer finalization: it excludes tokenizer copy, evaluation, cleanup, DDP barrier, judge and filesystem durability. The parent is the actual owner single-point writer. Both arms export *the same* eight-step trained model, not independently optimized trajectories; no training code changed. The 4,959-point diagnostic repeats the observed losses with generated timestamps, not 4,959 measured training updates. All curves matched byte-for-byte and all reloaded checkpoint tensors matched the source. Separate checks cover stale/empty files, 511/512/513 records, signed zero, small/large FP64 values and timestamp rounding.

| Points | Seed | Curve ms, reference → batch (medians) | Median paired curve ratio | Median paired enclosing-stage ratio |
|---|---:|---:|---:|---:|
|8|56|0.737 → 0.309|2.413×|1.077×|
|8|57|0.720 → 0.306|2.350×|1.046×|
|4,959|56|886.428 → 94.157|10.008×|9.066×|
|4,959|57|792.240 → 86.948|8.687×|8.044×|

The absolute long-curve saving was about 0.7–0.8 seconds on this filesystem. Production checkpoints are much larger; do not extrapolate the enclosing ratio to their saves, to H100 steps, or to train-plus-score time. GPU scalar transfer behavior is unmeasured. This is a low-priority exact-output finalization change; retain the frozen short-run archive.

Reproduce with `NANOTB_ROOT=/task OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I -B check.py /opt/start/arch/inkling_2_mini --seed SEED` for seeds 56 and 57. `results.json` contains all paired durations. Only train-only crops used; all test artifacts generated in temporary diagnostic directories. No dev read or judged run.
