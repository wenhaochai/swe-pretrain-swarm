# sr-71/d-deep24-profile: where the 1-hour leader's GPU step time goes (group D, #0fcdb9c)

This is the judged nanotb/336 submission (sr-26/exp08-deep24-dsir-macro-pema-60m@4e0539ed) with a profiler added. All 15
file hashes were checked against auto/336.json. Three things change:

1. `kprof.py` times every training step on rank 0 with CUDA events, resolved at the end so no extra synchronization is
   added.
   - At the trainer's own `prof_tag` step (stage_steps == 25) of each stage, it runs one torch.profiler pass with CUDA
     activity.
   - That pass reports the top kernels, a split by category, and the trainer's fwd/CE/bwd/opt line.
2. `train.py` wraps `run_step` in `KP.step(...)`, and `main()` calls `KP.report()` last.
3. `--target_train_wall` defaults to 1000 s instead of 3505 s (budget.json is 1800 s). All stages still run, but the dev
   score is not comparable to 0.12120.

The model, optimizer and data path are unchanged. The other 13 files are on the parent branch.

## Result

Job 7 (archive 0249a14d) is pending.

Builds-on: sr-26/exp08-deep24-dsir-macro-pema-60m@4e0539ed
