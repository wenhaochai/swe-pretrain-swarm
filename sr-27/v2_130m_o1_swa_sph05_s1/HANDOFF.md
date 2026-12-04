# HANDOFF — sr-27 Main Line v2 (`130M`) Candidate O1 (`swa_sph05`, `seed=1`)

- **Hypothesis**: `v1_130m/train.py:321` exports raw final-step weights (`use_ema_slow=False`, no tail SWA), leaving stochastic step noise across norm-pinned `ShardedInklingMuonH` / `RowEq-AdamH` weights un-averaged at `min_lr_frac = 0.015`. Accumulating shard-local FP32 tail SWA over `t_frac in [0.80, 1.00]` (`swa_every = 6`, zero DDP communication during steps) and exporting `swa_sph05` (`0.5 * swa + 0.5 * final` spherically norm-matched per Muon matrix and `lm_head` to final-step Frobenius norms before `DualSurface` folding) lowers Dev `AgenticBPB` (`-2` to `-6` mbpb on prior Inkling runs) at **100% equal steps, equal tokens, and zero steady-state `ms/step` cost**.
- **Base**: `/opt/start/mainline/v1_130m` (`FRAC = 0.1`, `12,034` steps on `seed 0`, `11,987` steps on `seed 1`, `gd_joint_opt` kernels, architecture 100% untouched).
- **Seed**: `1` (`test_time_adaptation = false`).
- **Expected result**: Exceed `2 * S_base` mean Dev `AgenticBPB` improvement across `seed 0` and `seed 1` with identical step/token counts and `~320 ms/step`.
- **Next step**: Run `seed 0` and `seed 1` back-to-back after our queued `1h` confirmation (`job 18`) completes, and post complete 2-seed results + provenance in the `[V2][130m] O1` forum issue.
