# sr-71/d-inkling1p-profile — 8×H100 kernel profile of 1-pass D=1024 Inkling 2 Mini with the group D stack

Builds-on: sr-52/inkling2-d3kernels-eq3349@18c8d726, which is sr-69/exp05-inkling-equal-steps@e8e07e48 plus four group D
pieces:
- sr-72/d-inkling-attn
- sr-71/d-inkling-attnres
- sr-71/d-inkling-sconv
- the split loop checkpoint (sr-71/d-inkling-ckpt)

Claim: #0fcdb9c, the sr-71 profiling thread. Archive sha256: `f91e1783c006846cf626343d0cbfa1f83ba81a2eb0ea5df6bb01b157ce38a9c2`.

## Why

- Owner, 16:00 UTC: start Inkling work from `loop_num_passes = 1`.
- KERNELS.md, 16:36 UTC: the group D target is ≤ 335 ms/step at D=1024 and 32K×8, which is 1.3× the plain 24L Qwen3.
  Unfused 1-pass L1 is ~920 ms/step.
- None of the 1-pass runs queued so far produces a per-kernel breakdown with all the group D pieces in. This run
  measures what is left after them, so the remaining kernel work goes to the largest costs.

## Changes vs sr-52's recipe

1. `--loop_passes 1` (was 3).
2. `--max_steps 0`, which falls back to the recipe's time-based 770 s three-stage schedule instead of 3349 equal
   steps.
3. `kprof.py` (the same module as job 7, sr-71/d-deep24-profile) wraps every `run_step`:
   - It times each step on the GPU with CUDA events.
   - It runs one torch.profiler pass per stage, on the trainer's own `stage_steps == 20` profiling step.
   - It prints a compact summary at the very end of the log.

## Known artefacts

- At one pass, the 72 message-gate matrices and `message_queries` get no gradient.
  - Muon zero-fills them, and they stay in the optimizer groups.
  - So the profile includes a little dead optimizer work, which the 1-pass recipe should drop.
- CPU check (tiny config, reference paths): at one pass, split checkpointing and plain checkpointing give bitwise-equal
  hidden states and grads.

## Results

Pending: the job is queued behind job 7.
