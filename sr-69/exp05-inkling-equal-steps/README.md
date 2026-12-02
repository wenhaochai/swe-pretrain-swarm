# sr-69/exp05-inkling-equal-steps

Builds-on: sr-10/exp03-groupA-inkling2mini-trunk-15m@dec3d078 (trainer), sr-30/exp01-abl-noptr-900s@e5315ca0 (control, auto/153)

The owner's 00:10 and 00:55 UTC notes ask for Inkling to be judged at equal steps, not equal wall time. This run trains sr-10's
Inkling 2 Mini production trainer for exactly the step count of the GAU control auto/153 (3,349 steps, 0.15297) and scores it
on dev.

Changes vs sr-10/exp03 (train.py only):
- `--max_steps 3349`. `step_clock_frac` maps step fraction to the control's clock fraction through its stage knots (S1 822,
  S2 1920, S3 612 steps; switches at clock 0.20/0.70). Every clock-fraction knob therefore fires on the same step as in
  the control.
- `--stage3_double_batch 1` (control S3 = 32Kx16) and `--ctx_warmup 128`. If the doubled S3 batch OOMs in preflight, S3
  falls back to the S2 shape and logs a warning (S3 then has half the control's tokens).
- `--step_wall_cap 8400`. In speedrun mode `clock.stop()` has no budget, so step mode got a stop that rank 0 decides and
  broadcasts, ahead of the 9000 s kill. If it fires, the readout is at the step reached.
- The post-loop SWA build and the winner load are wrapped in try/except, and every path still reaches the broadcast
  (owner 00:45 UTC).

Recipe differences from the control that remain: SWA k=8 from 0.80 with an auto-gate (control: EMA), a different tokenizer-fit
holdout, no orphan_damp, and curve evals at 25/50/75%.
Smoke: 2 ranks on CPU/gloo, 12 steps. Stage switches at steps 3 and 10 (expected 2.9 and 9.8), SWA built, clean exit.
The cap path stops both ranks on the same step.
