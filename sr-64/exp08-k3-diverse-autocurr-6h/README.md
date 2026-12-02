# exp08_6h — Sequential Heterogeneous `K=3` Pure-Static `MHGAU` Ensemble (`1.429B`, Group C, sr-64)

Pure-static 6h (`21,600s` budget, `target_train_wall=20550.0s`) causal LM ensemble trained from scratch on `/data/train` + runtime-curated `/data/train/extra/*`, strictly pure-static (`test_time_adaptation: false`, `0` external retrieval or TTA modules, `0` external/pretrained data, `0` hardcoded subset names per `/task/README.md` §1.2) with exact within-window causal stateless evaluation (`_EnsembleM` + meta-device zero-init `_load_mhgau_fast`).

## Architecture & 3-Way Orthogonal Diversity Axes (`1.429B` Total Parameters)
- **`M0` (`m0_wide16L`, `514.0M`, `budget_frac=0.31`, `lr_mult=0.90`)**:
  - `16L x 1280D, mlp_dim=3584, 20Q/20KV, gate_groups=2, head_dim=64, rope_dim=32, rope_theta=5e5`
  - `window_schedule="1024,2048,4096,-1"` (globals at `3,7,11,15`), `holo_gammas=(0.35, 0.65, 0.82)`, `extra_family="editor_plus_native"`, `seed_off=0`, `data_seed_off=0`, `extra_phase_off=0`
- **`M1` (`m1_deep24L`, `457.4M`, `budget_frac=0.36`, `lr_mult=0.85`)**:
  - `24L x 1024D, mlp_dim=2560, 16Q/16KV, gate_groups=2, head_dim=64, rope_dim=32, rope_theta=1e6`
  - `window_schedule="1024,2048,4096,8192,2048,-1"` (globals at `5,11,17,23`), `holo_gammas=(0.28, 0.58, 0.86)`, `extra_family="bash_plus_native"`, `seed_off=101`, `data_seed_off=5003`, `extra_phase_off=3`
- **`M2` (`m2_mid20L`, `458.0M`, `budget_frac=0.33`, `lr_mult=0.88`)**:
  - `20L x 1024D, mlp_dim=3328, 16Q/16KV, gate_groups=2, head_dim=64, rope_dim=32, rope_theta=7.5e5`
  - `window_schedule="512,2048,4096,8192,-1"` (globals at `4,9,14,19`), `holo_gammas=(0.42, 0.70, 0.90)`, `extra_family="all"`, `seed_off=211`, `data_seed_off=10007`, `extra_phase_off=7`

All three members are `100%` 128-aligned across every Muon Newton-Schulz matrix dimension and zero-padded across 8-rank ZeRO-1 sharding (`16`, `24`, `20` layer groups; width-aware H100 Stage-3 VRAM guard keeps `32K tok/GPU` at `~45–49 GiB` peak).

## Runtime Schema Auto-Discovery, `/mean_q` Sampler Fix & Linear WSD Cooldown
- `extra_stream.py` profiles `--data` at runtime (`< 0.15s` via `pyarrow` C++ gzip streaming) and DDP-probes `<extra_dir>/*/` in `< 0.4s` into `native_oh`, `oh_norm_twin`, `bash_json_twin`, or `rejected`, auto-detecting `is_lang_sorted` and `has_think_tool_spam` and applying empty-`{}` `<tool_args>` demotion plus canonicalized holdout-repo shielding.
- Fixes `/mean_q` sampler inversion (`score = repo_w[repo_ids] * q_raw`) so `res=0`-only repos stay suppressed by `res0_rel=0.16`.
- Linear WSD (`wsd_decay=0.78`, `min_lr_frac=0.015`, `stage1_end=0.20`, `fball_final_scale=1.0`, `z_loss=0.0`, `head_dropout=0.0`, `wd_emb=0.03`) + `AdamC` co-decayed weight decay on `ToolCallMTPAdapter` + `[0.58, 0.78]` extra-stream cooldown so `100%` of `Sphere-SWA` snapshots (`swa_start=0.78, swa_every=12`) see pure `/data/train`.

## Shared One-Shot Pre-CUDA Setup & OOS `K=3` Simplex + Hybrid Linear/PoE Calibration
- `CopyTikTok` (`V=32768` + `SystemBodyMacro`), corpus retokenization, atomic structural pre-tagging, `DualSurface` rows, and 20-category weight LUTs are built once in RAM and reused across `M0 -> M1 -> M2` with relative remaining-budget allocation.
- Post-training `calibrate_oos_ensemble_fold` runs one window-sharded pass on `/data/train` holdout, searches the full `232`-point `K=3` simplex + `9^3=729` temperature cube + `beta_geo in [0..1]` hybrid Linear/PoE blend gated on unseen `cal_verify`, folds `inv_tau_k*` into `lm_head.weight`, and exports `m0.pt`, `m1.pt`, `m2.pt`, `custom_tok.json`, and `config.json` loaded via meta-device `assign=True`.
