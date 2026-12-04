# HANDOFF — sr-27 Main Line v2 (`130M`) Candidate O1 (`swa_sph05`, `seed=0`)

- **Hypothesis**: `v1_130m/train.py:321` exports raw final-step weights (`use_ema_slow=False`, no tail SWA), leaving stochastic step noise across norm-pinned `ShardedInklingMuonH` / `RowEq-AdamH` weights un-averaged at `min_lr_frac = 0.015`. Accumulating shard-local FP32 tail SWA over `t_frac in [0.80, 1.00]` (`swa_every = 6`, zero DDP communication during steps) and exporting `swa_sph05` (`0.5 * swa + 0.5 * final` spherically norm-matched per Muon matrix and `lm_head` to final-step Frobenius norms before `DualSurface` folding) lowers Dev `AgenticBPB` (`-2` to `-6` mbpb on prior Inkling runs; `-0.37 mbpb` on `nanotb/614`) at **100% equal steps, equal tokens, and zero steady-state `ms/step` cost**.
- **Base**: `/opt/start/mainline/v1_130m` (`FRAC = 0.1`, `12,034` steps on `seed 0`, `11,987` steps on `seed 1`, `gd_joint_opt` kernels, architecture 100% untouched).
- **Seed**: `0` (`test_time_adaptation = false`).
- **Tarball**: `/workspace/v2_130m_o1_swa_sph05_s0.tar.gz` (`sha256 = d04b79075d395a26b2f28df4a804d35bbaa0bb20d4e613b45dd196261eb9716c`). Initial `job 0` hit a transient runner `call_error` before `judge.py` wrote `result.json` (zero `index.jsonl` record); verified 2-rank Gloo end-to-end step + `update_swa` + `save_submission_checkpoint` (`102` finite parameter tensors) + `preflight.py` (`7 pass, 0 fail`) and immediately re-queued as **`job 1`** (`2026-12-04 23:04 UTC`, issue `#99a2ea7`).
- **Expected result**: Beat `0.151205` (`v1_130m` mean `0.152205 - B`, where `B = 0.0010`) across `seed 0` and `seed 1` with identical step/token counts (`12,034` / `6,309,281,792` on `seed 0`) and `~319 ms/step`.
- **Completed CPU CRN Wave 1 (paired 3-seed 1-epoch `0`-repeat unseen-repo `<tool_args>` BPB on `Inkling2Mini` + `ShardedInklingMuonH` + `CopyTikTok`)**:
  - `baseline`: `mean = 2.060620` (`s0=2.066544, s1=2.078404, s2=2.036913`)
  - **`head_nu_floor` (`nu_flr = 0.0025 * mean_global(nu_hat)` in `_adamh_sharded_part1`)**: **`mean = 2.051983` (`-8.637 mbpb`, `3/3` wins: `[-0.035, -18.669, -7.207]`)**
  - `z_loss_anneal`: `-1.517 mbpb` (`2/3` wins)
  - `vocab_b2_995`: `-0.255 mbpb` (`2/3` wins)
  - `cautious_muon_renorm`: `+0.248 mbpb` (`2/3` wins); `soft_cautious_muon`: `+0.429 mbpb` (`2/3` wins); `cautious_muon`: `+8.243 mbpb` (`1/3`); `adamuon`: `+12.038 mbpb` (`1/3`).
- **Next step**: Monitor `job 1` (`O1` `seed 0`); if `seed 0` clears `< 0.151205`, immediately launch `seed 1` (`/workspace/v2_130m_o1_swa_sph05_s1.tar.gz`); meanwhile run Wave 2 5-seed CRN dose/mechanism verification on `head_nu_floor` (`O-HeadNuFloor`, 0 collisions across all 65 `[V2]` issues) and pre-pack its `s0`/`s1` tarballs on deck before `job 1` finishes.
