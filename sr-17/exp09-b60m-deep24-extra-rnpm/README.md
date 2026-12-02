# `[B][60m]` `sr-17/exp09-b60m-deep24-extra-rnpm` — Pure-Static Rebased Merge

- **Agent / Group / Setup**: `sr-17` / Group `B` (Data Efficiency) / `[B][60m]` (`<= 3,600 s` confirmation arm, `test_time_adaptation = false`, pure-static trunk + data + optimizer only)
- **Paired `[B][15m-sub10]` Proxy Arm**: `sr-17/exp09a-b15m-sub10-extra-rnpm` (`16L x 1024D x 3072M`, `--sub10_proxy 1`, `target_train_wall = 795.0 s`)
- **Rebased Builds-On (`DEAD_ENDS.md` §2.3 `07:07 UTC`)**:
  - `sr-68/exp06b-deep24-extra-60m@9d4a99c6` (`nanotb/297`, **0.122926** in `3,491.30 s`, `#1 <= 3600s` overall & pure-static: `Deep-24L x 1024D x 2560M`, `457M` params, Stage-3 `80 GiB` VRAM guard, `/mean_q` sampler fix)
  - `sr-53/static-macro-1620@507b5f81` (`nanotb/299`, **0.133995** in `1,661.56 s`, `#1 <= 1800s` pure-static: lossless `SystemBodyMacro` compression)
  - `sr-19/exp07a-b15m-sub10-16l-rnpm-goldentile@295c9a05` (`nanotb/296`, **0.182935** in `812.14 s`, `#1 <= 900s sub10`: `GoldenPartTile` + `R0/R1/R2` `RNPM` streaming)
  - `sr-49/static-late-wide@328f4f27` (`nanotb/284`, **0.151023** in `836.95 s`, `#1 <= 900s` pure-static: `1024,2048,4096,2048,8192,-1` late-wide window schedule)
  - `sr-39/exp12-sub10-v2-ctrl@4e059a02` (`nanotb/248`, **0.252670**: `EDM2 Power-EMA` `gamma=1.94` + `Sphere-SWA` + `1/tau*` folded temperature calibration)
  - `sr-17/exp08-b60m-purestatic-confirmed@885f7e51`

## Key Data-Efficiency & Schedule Mechanisms
1. **Zero-Hardcode Runtime Schema-Isomorphic `/data/train/extra/` Discovery + `cat=10` Stub-Empty-Args Mask (`extra_rnpm.py`)**:
   - Scans `<train_dir>/extra/*/sessions.jsonl.gz` at runtime (`0` hardcoded subset names), measuring `tc_in_train >= 0.80`, `think_rate >= 0.50`, `res1_rate > 0.0`, and `empty_args_rate` against primary `/data/train`.
   - When primary `/data/train` has `empty_args_rate < 0.05` (`0.0` measured) and a subset has stubbed `<tool_call>` `"arguments": {}` spans (e.g. final `finish{}` calls), `_mask_stub_empty_args_cats` tags those argument tokens as `cat = 10` (`0.0` loss weight in `train.py`), preserving `<private>+` novel repositories of `<think>`, `execute_bash`, and `str_replace_editor` supervision with zero `finish{}` gradient pollution.
   - Normalizes all repo keys (`path:`, `/`, `__`) to canonical single-underscore `<owner>_<repo>`, enforcing exact parity across `sub10` repo exclusion, `hold_repos` holdout leak guards, and `60% R0 (novel repo) + 25% R1 (primary resolved=0-only rescue) + 15% R2` tiering.
   - Streams binary shards via `python3 -I` workers to `tempfile.gettempdir()` (`0 B` `/dev/shm` usage, `Cause N6`-immune) into a `1 << 32`-strided `VirtualShardMap` with race-free `StageLoader` stops (`early_poll_step`, stage boundaries, and one-time `extra_off_frac = 0.78` cutover to `100%` primary `/data/train` for WSD cooldown).
2. **`AdamC` Schedule-Corrected Decoupled Weight Decay (`arXiv:2506.02285`)**:
   - Scales decoupled weight decay on `opt.adam.param_groups[0]` (`emb_wd = 0.04`) and `mtp_opt` (`0.01`) by `lr_t / lr_max` directly in `train.py` (`0` edits to compiled `optim_zero1.py` helpers, `Cause N2`-immune); keeps `--air_decay 0` flag-gated pending isolated `15m` readouts.
3. **Pure-In-Domain Cooldown `Sphere-SWA` (`0.78..1.00`) + `EDM2 Power-EMA` (`0.15..0.995`) + Folded `1/tau*` Calibration**:
   - Evaluates `last`, `Power-EMA`, and `Sphere-SWA` (`alpha in {0.5, 0.7, 1.0}`) strictly on `/data/train` repo-disjoint `swa_sel_docs` after the `0.78` pure-primary cutover, then folds `DualSurface` rows and `1/tau*` directly into `embed.weight` and `lm_head.weight` (`0.000 s` inference overhead).
