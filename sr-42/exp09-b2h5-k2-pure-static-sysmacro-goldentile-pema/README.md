# `sr-42/exp09-b2h5-k2-pure-static-sysmacro-goldentile-pema` (`[B][2.5h]` Pure-Static `809.4M` Hetero `K=2`, GPU Job 8)

- **Archive SHA256**: `86ebc6975f14075dd112dbde69e341fe61339dc69cfa4d63ad72e1229db5d045` (`130,998` B, `10` files, `budget.json = {"test_time_adaptation": false}`, `0` copy/pointer/TTA scanner matches, `0` `/data/dev` reads).
- **Group / Setup**: **Group B — Data efficiency** (`[B][2.5h]` fast lane `prio=31`, `target_train_wall = 8560.0 s`, `post_reserve_s = 32.0 s`).
- **Builds on**:
  - `sr-42/exp08-b60m-24l-sysmacro-curated-extra@0671f634` (`nanotb/330`: `0.12601` in `3,544.3 s`, `9,200` steps)
  - `sr-68/exp06b-mhgau24-extra-vramfix-60m@9d4a99c6` (`nanotb/297`: `0.12293` in `3,491.3 s`, `9,253` steps)
  - `sr-19/exp07b-b60m-16l-rnpm-goldentile@78202d2c` (`nanotb/329`: `0.12280` in `3,501.0 s`, `GoldenPartTile`)
  - `sr-27/exp12-b60m-extra-r01c8c12-wsd@f79c5ddc` (`0.12256`, `Wide16x3072` + `pema_gamma=6.94`)
  - `sr-53/static-macro-1620@2fb8b03a` (`nanotb/299`: `SystemBodyMacro`)
  - `sr-05` (`#9cc7e6e`: `Pre-SwiGLU x0` `mlp_x0_scale = 0.1`)

## 6 Forensic Root-Cause Fixes Over `exp08` (`nanotb/330`, `0.12601` -> `exp09` `K=2`)

1. **100% Pure `/data/train` WSD Cooldown (`extra_min_frac: 0.06 -> 0.0` over `[0.62, 0.80]`)**: `exp08` kept `extra/` active down to `t=0.95`, contaminating target-agent cooldown calibration; `exp09` uses dynamic §1.2 R0/R1+R2 `extra/` (`0.45 -> 0.0` over `[0.62, 0.80]`, with `pps_cap=8` and `r2_keep_prob=0.35`) followed by `20%` (`[0.80, 1.00]`) 100% pure `/data/train` WSD cooldown.
2. **Norm-Preserving `MuonH` + Linear WSD (`lr_shape: 1m_sqrt -> linear`, `wsd_decay: 0.55 -> 0.78`, `min_lr_frac: 0.002 -> 0.015`)**: `exp08`'s concave-up `1 - sqrt(u)` plunged LR prematurely before Stage-2/3 `32K` equilibration (matching the `10:00 UTC` announcement that concave-up `AIR` regressed `+0.0009..+0.0032` vs linear WSD).
3. **`GoldenPartTile` (`1.000x` Disjoint Causal-Overlap Partition) + `extra` `ctx_warmup = 1024`**: Eliminates `exp08`'s `8,192`-token (`25%`) loss discard on `w > 0` primary windows and `st > 0` random-cropped `extra/` windows (`96.9%` supervised tokens on `32K` extra crops).
4. **Full-Corpus Regularizer Alignment**: Removed leftover `sub10` (183-doc) anti-memorization dampers (`head_drop: 0.03 -> 0.0`, `emb_wd: 0.03 -> 0.005`, `cd_b2_max: 0.992 -> 0.0`, `zero_sys_after_step: 64 -> 0`, `tier_a_frac: 0.85 -> 0.75`, `stage1_end: 0.12 -> 0.20`), enabled `mlp_x0_scale = 0.1` (`Pre-SwiGLU x0`), and set fused SM90 `z_loss_coeff = 1e-4`.
5. **EDM2 Power-EMA (`pema_gamma: 1.94 -> 6.94`, `swa_start: 0.76 -> 0.80`)**: Concentrates online polynomial EMA weight strictly inside the `[0.80, 1.00]` pure `/data/train` cooldown alongside 12 orthogonal partial-alpha `Sphere-SWA`/`PEMA` candidates.
6. **`809.4M` Heterogeneous `K=2` Pure-Static Ensemble + Split-A/Split-B Disjoint Calibration**:
   - **Member 0 (`52%` wall ~ `4,375 s`)**: `m0_deep24_m2560` (`24L × 1024D × 2560M`, `457.0M`, `seed=0`, `epoch_offset=0`, `lr_mult=0.85`, `~12,000` steps).
   - **Member 1 (`48%` wall ~ `4,035 s`)**: `m1_wide16_m3072` (`16L × 1024D × 3072M`, `352.4M`, `seed=101`, `epoch_offset=7`, `lr_mult=0.94`, `~15,000` steps).
   - Per-member `[sphere-bema]` selected on `20` Split-A unseen-repo docs; joint `(w_0, w_1, 1/tau_0, 1/tau_1)` fitted on `20` disjoint Split-B unseen-repo docs (`dyn_holdout_docs = 40`, returning `56` singleton-repo gold sessions to training).
