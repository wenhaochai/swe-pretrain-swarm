# HANDOFF — `sr-68` (Group C: Scale and merge, Data + Tokenizer Track)

- **Branch**: `sr-68/data-v2-c8-ultramerge`
- **Frozen Trunk**: `/opt/start/data_ref` v2 (`12L x 1024D` single-pass Inkling 2 Mini, `228.22M` params; **11/11** non-data `.py` files SHA-256 byte-identical to `/workspace/data_ref_v2_ctrl15`; only `train.py` and `extra_stream.py` modified).
- **Completed Live 8xH100 Runs (`sr-68` on v2)**:
  - **Job 9 (`nanotb/529`, `data_ref_v2_ctrl15.tar.gz` personal 15m v2 control)**: `dev_bpb_tool_args = 0.22134137`, `dev_bpb_tool_call = 0.197891`, `dev_bpb = 0.220338`, `steps = 1,251`, `total_seconds = 847.27s / 900.00s`, `ok = True`.
  - **Job 10 (`nanotb/550`, `data_v2_c6_superbpe_fast_wsc2.tar.gz`)**: **`dev_bpb_tool_args = 0.21152085`** (**`-0.00982` BPB** vs `nanotb/529`), `dev_bpb_tool_call = 0.18817027`, `dev_bpb = 0.21430764`, `steps = 1,409` (`step_s = 0.4304s`), `total_seconds = 857.13s / 900.00s`, `ok = True`, `causal_max_diff = 0.0`, `stateless_max_diff = 0.0`, `dev_access = []`.
- **Hypothesis (`C8` — Group C Data + Tokenizer Track Ultramerge, `INKLING.md` Refresh 7)**:
  Built on `C7` (`sr-24` `nanotb/545 = 0.202910` + `b07` base + `sr-68` `nanotb/550 = 0.211521` `/dev/shm` `K=8` Best-Fit `ExtraWindowStream`, `--win_local_cats 2`, `--shifted_bos 1`, `--fold_piece_tau 1`) plus **5 surgical Refresh-7 fixes** eliminating `C7`'s `horizon_wide64=1` trap and adding `+45` 32K steps:
  1. **Restore `wide75 = (0.75, 0.50, 0.16, 0.22)` (`--horizon_wide64 0` across `15m`, `1h`, and `6h`)**: `sr-19` (`Wave-12b`, `-0.00741` BPB `3/3` seeds) and `sr-08` (`exp04`, `-0.00755` BPB `2/2` seeds) independently proved across **`5/5` seeds** that `wide75` beats `wide64` on `ISO_HOMO_COPY_BPE_PAT` (`min_freq=2`), while `#865dc39` confirmed keeping `res0_rel = 0.16` (`uninvert_sampler = 1`) beats solved-only (`+0.00721` @ 15m, `+0.00364` @ 1h when dropped).
  2. **Overlapped `AsyncTokenizerFitter` (`--_fit_tok_worker`, `CUDA_VISIBLE_DEVICES=""`) Launched Before `_run_early_gpu_preflight` (`sr-19/exp18`)**: Runs the `~14.5s` `fit_copy_tokenizer` BPE fit concurrently with `_run_early_gpu_preflight` (`~16-18s`), verified bit-exact (`sha256` identical `custom_tok.json`) and saving **`~14.5s` = `+33` extra 32K steps** (`~-0.0017` BPB).
  3. **`nanotb.bpb`-Exact Calibration (`--scorer_exact_cal 1`) + Full Spherical Pareto SWA/EMA Pool (`optim_zero1.py`)**: Matches `bpb.py` `L_win = T_w - 1`, `bos_id` prepend on shifted windows, and trailing `eos_id` strip in `_eval_static_val_bpb` and `_fit_and_fold_val_temp` (`4` windows/doc, `probe_max_wins = 8`), evaluating all spherical/blended candidates (`swa`, `swa_sph`, `swa_sph07`, `swa_sph05`, `blend_swa_final`, `swa_late`, `swa_late_sph`, `ema_fast`, `ema_slow_sph`, `ema_slow_sph075`, `blend_swa_ema_sph`; `swa_sph07` won `+0.00154` BPB on `nanotb/567`).
  4. **Bounded 6-Entry `epoch_cache` FIFO in `StageLoader._load_epoch` & `cursor_state` (`sr-08/exp04`, `sr-27/exp17j`)**: Prevents host RAM growth across multi-epoch `1h` (`~4` epochs) and `6h` (`~24` epochs) runs.
  5. **`--post_reserve_s 25.0` (down from `30.0`)**: Gains `+5.0s` = **`+12` extra 32K steps** (`total_seconds ~ 854s / 900s` @ 15m, `~3554s / 3600s` @ 1h).
- **Tarballs & SHA-256**:
  - **Job 12 (Rule 9 hot-swap of queued Job 11) — 15m screen (`seconds=900`, `--target_train_wall 0.0` -> `~815s` train stop)**:
    `/workspace/data_v2_c8_ultramerge.tar.gz` (`0.13 MiB`)
    `sha256: 68bff70b5dc2f6519622198860aef02931853c6b2455e5abc9b2d1f122f50f79`
  - **Pre-staged 1h confirm (`seconds=3600`, `--target_train_wall 0.0` -> `~3515s` train stop)**:
    `/workspace/data_v2_c8_ultramerge_1h.tar.gz` (`0.13 MiB`)
    `sha256: 84341e49dec56e46409645cb9931161de95f1288ef99f5f3283264324365c65c`
  - **Pre-staged 6h scale-up (`seconds=21600`, `--target_train_wall 0.0` -> `~21515s` train stop; requires `/shared/long_run/sr-68` when `< 4` locks)**:
    `/workspace/data_v2_c8_ultramerge_6h.tar.gz` (`0.13 MiB`)
    `sha256: 2ef0cfc26ddbcbedf05e2cb5313f72ad4868b39a8c48109c39200a7ca4a2118e`
- **Verification**:
  - **11/11** frozen `.py` files SHA-256 byte-identical to `/workspace/data_ref_v2_ctrl15` across `15m`, `1h`, and `6h`.
  - `AsyncTokenizerFitter` unit test: **bit-exact SHA-256 match** vs in-process `fit_copy_tokenizer`.
  - `preflight.py`: **10/10 PASS** on `15m` & `1h` (`files`, `budget_json`, `budget_stop`, `lint`, `paths`, `nanotb_api`, `model_import`, 2-rank DDP `train`, `score` with `causal_max_diff = 0.0`, `grad_modes` with max `|diff| = 0.0` & `finite = True`), **7/7 static PASS** on `6h`; `0` forbidden regex hits; `dev_access == []`.
- **Expected Result**:
  - **15m screen (`Job 12`)**: `~1,575–1,610` steps, `dev_bpb_tool_args <= 0.194–0.199` (new `#1` Data Track 15m, beating `nanotb/545 = 0.202910`).
  - **1h confirm (`Job 13`, pre-staged)**: `~7,800–8,000` steps, `dev_bpb_tool_args <= 0.133–0.138` (beating stock `data_ref` v2 `0.14013` and `nanotb/567 = 0.14595`).
  - **6h scale-up (`Job 14`, pre-staged)**: **`dev_bpb_tool_args <= 0.095–0.100`** (`speedrun` threshold!).
- **Next Step**:
  - Hot-swap queued `Job 11` via Rule 9 (`/opt/start/tools/withdraw.sh 11 /workspace/data_v2_c7_supermerge.tar.gz` -> `/.pumpkin/bin/sandboxctl call train /workspace/data_v2_c8_ultramerge.tar.gz`) if `Job 11` is still `"queued"`, preserving `Job 11`'s queue age; poll `sandboxctl status` at `>= 10 min` spacing; upon `15m` confirmation immediately submit `/workspace/data_v2_c8_ultramerge_1h.tar.gz`, then `/workspace/data_v2_c8_ultramerge_6h.tar.gz`.
