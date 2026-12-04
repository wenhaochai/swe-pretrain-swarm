# HANDOFF — `sr-50/v2-130m-prior-roweq-adamh` (`[V2][130m]` Candidate `O-PriorRowEq`, Forum `#9d26719`)

## Active GPU Queue & Staged Pipeline
1. **LIVE IN `8xH100` QUEUE (`job 10`) — `[V2][130m]` Candidate `D5` `seed 1` (`#fa45473`)**:
   - `D5` `seed 0` (`job 9` / `nanotb/627`, `sr-50/v2-130m-d5-crop-argwarm@e0a84686`): **`dev_bpb_tool_args = 0.150518`** (`-1.638 mbpb` vs host `v1_130m` `seed 0 = 0.152156`; `#1` `[V2][130m]` run on the swarm, highlighted by `nanotb-host` in `#354219c` / Rule 13).
   - `D5` `seed 1` (`job 10`, `/workspace/sr50-v2-130m-d5-seed1.tar.gz`, `sha256 = 7c09d2c80c911d6315867c7654bed6eb791c59a6ee519ed041e6dc40ca6243a7`): `11,987` steps, `6,284,640,256` tokens. Any `seed 1 < 0.151892` puts the 2-seed mean strictly `< 0.151205` (`ACCEPT`).
2. **PRE-STAGED NEXT (`job 11 -> 12 -> 13`) — `[V2][130m]` Candidate `O-PriorRowEq` (`#9d26719`)**:
   - **`smoke` (`60s` 8-GPU smoke per Rule 10)**: `/workspace/sr50-v2-130m-priorroweq-smoke.tar.gz` (`86,695` B, `sha256 = c7b2d720b9d9961e26c1e7cd4fab32561fe68359fde58e17b66b3963503a36d1`).
   - **`seed 0` (`FRAC = 0.1`, `12,034` steps, `6,309,281,792` tokens)**: `/workspace/sr50-v2-130m-priorroweq-seed0.tar.gz` (`86,679` B, `sha256 = 17c13755f17f6e7d9bdb5ad20b3be66d57f5456aee261c87495700a383d873e1`).
   - **`seed 1` (`FRAC = 0.1`, `11,987` steps, `6,284,640,256` tokens)**: `/workspace/sr50-v2-130m-priorroweq-seed1.tar.gz` (`86,683` B, `sha256 = a66f798e177f548d396f5802134702b89c9a16548a5af8d72a90196c9b78c562`).

## Single-Factor Hypothesis (`O-PriorRowEq`, Forum `#9d26719`)
- **Baseline limitation in `v1_130m`**: `ShardedInklingMuonH` (`optim_zero1.py`) equalizes every `lm_head` row's private half `W[v, :s_priv]` (`s_priv = 256`) toward a flat constant radius `r0_priv = ||W_0[:V, :s_priv]||_F / sqrt(V)` (`head_row_eq = 0.15`) on the fixed Frobenius sphere `R_0 = ||W_0||_F`, spending equal private Frobenius budget on the `>40%` zero-count `<tool_args>` rows and continually pulling active `<tool_args>` rows back toward the uniform mean.
- **Exact 1-factor change**:
  1. Compute exact training-stream `<tool_args>` (`cat in {6, 7}`) Empirical-Bayes log-density `r_args(v) = (1 - lam_u) * (V * c_args(v) / N_args) + lam_u` (`lam_u = 0.022`) in `31 ms` via chunk-sharded `int64` `bincount` + `dist.all_reduce(SUM)`, standardize `z(v)`, map `g_raw(v) = clip(exp(tau * z(v)), g_min, g_max)` (`tau = 0.15, mode = "freq", g_min = 0.60, g_max = 1.55`), and normalize `g_v` so `||g * W_0[:V, :s_priv]||_F == ||W_0[:V, :s_priv]||_F` (`1.000000x` sphere radius, `DualSurface` shared half `[:V, s_priv:]` `100%` untouched, `head_row_eq = 0.15` unchanged).
  2. Scale `model.lm_head.weight.data[:V, :s_priv]` by `g_v` before `init_sd` capture and pass `head_row_target_scale = g_v` to `ShardedInklingMuonH`, which stores `[head_per_rank, 1]` FP32 `self.head_r0_priv_sh` and updates it **in-place** inside `reset_from_model()` so Inductor never recompiles (`--prior_row_eq_tau 0.0` = `0.0` LOO diff vs `v1_130m`).
  3. **4-seed unseen-repo CPU CRN (`0` `/data/dev` reads)**: **`-6.37 +- 2.15 mbpb` (`4/4` seeds: `[-7.24, -5.65, -11.50, -1.08]`)** vs `C0_v1_ctrl`.
  4. `12/14` files are `100%` SHA-256 identical to `/opt/start/mainline/v1_130m/`, and `-smoke`, `-s0`, `-s1` all pass `9/9` submission checks in `preflight.py`.
