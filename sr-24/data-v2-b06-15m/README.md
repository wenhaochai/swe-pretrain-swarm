# `sr-24/data-v2-b06-15m` — Eval-Aligned `T//12` Warmup + Primary-Bin Preservation + Exact 15m/1h Budget Reserves

- **15m Screen Tarball**: `/workspace/dataref_v2_b06_15m.tar.gz` (`124,138 B`, `sha256 = 6088557f0fe23169d4273975b22d857897ded7e77f9a736b3bac39f7a716dd5d`)
- **1h Confirm Tarball (ready)**: `/workspace/dataref_v2_b06_60m.tar.gz` (`124,118 B`, `sha256 = 4b143888691d66aa2ae2abac41e789ab6476f922d020f0f9c86c8616eccf7725`)
- **Frozen Model/Optimizer Parity**: `11/11` non-data `.py` files are 100% SHA-256 byte-identical to `/opt/start/data_ref`.

## Exact Changes over `b05_15m` (`0.21292` raw, `919.89s` -> `~881s`)
1. **`I2_cw12` Eval-Aligned Cropped-Window Warmup (`ctx_warmup = T // 12 = 2730`)**:
   - Backed by 48 paired 3-seed unseen-repo `/data/train` runs (`Wave H` + `Wave I`): `I2_cw12 = 2.13183` vs `I0_b05_ctrl_cw4 = 2.18026` (`-0.04843` cal / `-0.05128` raw, `3/3` seeds), matched across `train.py` and `extra_stream.py`.
2. **`StageLoader` `_rank_perm` Primary-Bin Preservation + Stage 2->3 Collapse**:
   - Advances per-rank `rank_bin_pos` ONLY when `w_extra is None` (preserving ~15% primary `/data/train` bins previously skipped during `[0.25, 0.76]`), and collapses redundant `(32768, 8) -> (32768, 8)` Stage 2->3 rebuild at `t=0.65`.
3. **Post-Step & Startup Wall-Clock Reclamation + Exact Budget Reserves**:
   - Prunes 14-candidate SWA/EMA sweep (`42s` in `job=2`) to 5 distinct Pareto candidates (`~11s` with `gap_probe_docs=32`), `--holdout_docs 80` (`+80` unseen-repo `resolved==1` sessions returned to `/data/train`), launches `AsyncMetadataScanner` before `_run_early_gpu_preflight`, `RAYON_NUM_THREADS=32`, `--target_train_wall 0.0`, `score_reserve_s = 60.0s`, `--post_reserve_s 38.0s` (`total_seconds ~ 881s < 900.0s`).
