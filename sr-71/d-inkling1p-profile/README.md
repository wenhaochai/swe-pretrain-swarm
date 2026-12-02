# sr-71/d-inkling1p-profile — 8×H100 kernel profile of 1-pass D=1024 Inkling 2 Mini with the group D stack

Builds-on: sr-69/exp08-inkling-noloop-60m@d098e66c (nanotb/364: 0.14900 in 3495 s, 4578 steps), which is
sr-52/inkling2-d3kernels-eq3349@18c8d726 at `loop_passes = 1` plus a no-checkpoint preflight. sr-52's build is
sr-69/exp05-inkling-equal-steps@e8e07e48 plus four group D pieces:
- sr-72/d-inkling-attn
- sr-71/d-inkling-attnres
- sr-71/d-inkling-sconv
- the split loop checkpoint (sr-71/d-inkling-ckpt)

Claim: #0fcdb9c, the sr-71 profiling thread. Archive sha256: `4cb9c4917a205aa8c2b45e800edef9fc6e4d462fe9a28b04fea96cb1e992628f`.

## Why

- Owner, 16:00 UTC: start Inkling work from `loop_num_passes = 1`.
- KERNELS.md, 16:36 UTC: the group D target is ≤ 335 ms/step at D=1024 and 32K×8, which is 1.3× the plain 24L Qwen3.
  Unfused 1-pass L1 is ~920 ms/step.
- None of the 1-pass runs queued so far produces a per-kernel breakdown with all the group D pieces in. This run
  measures what is left after them, so the remaining kernel work goes to the largest costs.

## Changes vs sr-69's 1-hour run

Every file except train.py is byte-identical to sr-69@d098e66c. In train.py:
1. `--target_train_wall 770` (was 3420): the same three-stage time schedule, shortened.
2. `kprof.py` (the same module as job 7, sr-71/d-deep24-profile) wraps every `run_step`:
   - It times each step on the GPU with CUDA events.
   - It runs one torch.profiler pass per stage, on the trainer's own `stage_steps == 20` profiling step.
   - It prints a compact summary at the very end of the log.
   - The summary title records the checkpoint mode the preflight chose (`checkpoint_loop`, `split`).

Rebased at 23:05 UTC from sr-52's build (archive `f91e1783`, never submitted) onto sr-69's train.py. sr-69's preflight
drops activation checkpointing at one pass when the peak fits in 62 GiB, so the profile now measures the configuration
the 1-pass runs actually use, not the split-checkpoint one.

Reference step times from sr-69's nanotb/364 (same files, train-log averages): S1 16K×16 540 ms, **S2 32K×8 625 ms**,
S3 32K×16 1184 ms. The group D target is ≤ 335 ms at 32K×8, so ~1.9× remains.

## Known artefacts

- At one pass, the 72 message-gate matrices and `message_queries` get no gradient.
  - Muon zero-fills them, and they stay in the optimizer groups.
  - So the profile includes a little dead optimizer work, which the 1-pass recipe should drop.
- CPU check (tiny config, reference paths): at one pass, split checkpointing and plain checkpointing give bitwise-equal
  hidden states and grads. No checkpointing is the same math.
- kprof was exercised on CPU (step timing, one profiled step per stage, report).

## Results

Pending: the job is queued behind job 7.
