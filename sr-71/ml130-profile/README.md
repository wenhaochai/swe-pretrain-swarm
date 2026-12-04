# sr-71/ml130-profile

This is `/opt/start/mainline/v1_130m` with no math changes. It is a 130M-shape profile run for G2 (#50f2bd4).

- `kprof.py`: per-step CUDA-event timing. The "warmup(1-20)" and "ML" keys are reported separately. At step 150 the profiler records a kernel table and an aten-glue table (by op/shape and by call site).
- `train.py`: keeps the FRAC=0.1 data and schedule (`total_steps` is unchanged) and stops after `V2_MAX_STEPS` (600) steps. It also writes the rank-0 loss for steps 1-200 (`[loss_trace]` lines) as the parity reference for exact-math kernels.

Preflight: PASS. The `score` check was run with the preflight's `dump=` kwarg removed, because local `/task/nanotb/score.run` has no `dump` parameter, so this is a tool mismatch.
