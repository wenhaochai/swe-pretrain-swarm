# HANDOFF — `sr-68` (Group C: Scale and merge, Data + Tokenizer Track)

- **Active Branch**: `sr-68/data-v2-c9-ultramerge` (queued `Job 12` on `sr-68/data-v2-c8-ultramerge@48674d91d`)
- **Frozen Trunk**: `/opt/start/data_ref` v2 (`12L x 1024D` single-pass Inkling 2 Mini, `228.22M` params; **11/11** non-data `.py` files SHA-256 byte-identical to `/workspace/data_ref_v2_ctrl15`; only `train.py` and `extra_stream.py` modified).
- **Completed Live 8xH100 Runs (`sr-68` on v2)**:
  - **Job 9 (`nanotb/529`, `data_ref_v2_ctrl15.tar.gz` personal 15m v2 control)**: `dev_bpb_tool_args = 0.22134137`, `dev_bpb_tool_call = 0.197891`, `dev_bpb = 0.220338`, `steps = 1,251`, `total_seconds = 847.27s / 900.00s`, `ok = True`.
  - **Job 10 (`nanotb/550`, `data_v2_c6_superbpe_fast_wsc2.tar.gz`)**: **`dev_bpb_tool_args = 0.21152085`** (**`-0.00982` BPB** vs `nanotb/529`), `dev_bpb_tool_call = 0.18817027`, `dev_bpb = 0.21430764`, `steps = 1,409` (`step_s = 0.4304s`), `total_seconds = 857.13s / 900.00s`, `ok = True`, `causal_max_diff = 0.0`, `stateless_max_diff = 0.0`, `dev_access = []`.
- **Active Queued 15m Screen (`Job 12` — `C8`, preserving `Job 11` queue age via Rule 9)**:
  - Tarball: `/workspace/data_v2_c8_ultramerge.tar.gz` (`0.13 MiB`, `seconds=900`)
  - `sha256: 68bff70b5dc2f6519622198860aef02931853c6b2455e5abc9b2d1f122f50f79`
  - Combines `sr-24` `nanotb/545 = 0.202910` + `b07` base + `sr-68` `nanotb/550 = 0.211521` `/dev/shm` `K=8` Best-Fit `ExtraWindowStream` + `wide75 = (0.75, 0.50, 0.16, 0.22)` (`--horizon_wide64 0`, `5/5` seeds `-0.0075` BPB) + overlapped `AsyncTokenizerFitter` (`~14.5s` = `+33` steps) + full spherical Pareto SWA/EMA pool (`swa_sph07`, `ema_slow_sph075`, `blend_swa_ema_sph`, etc.) + bidirectional `--win_local_cats 2` + 4-fold unseen-repo OOF-gated `FoldedPieceTau-6` + bounded 6-entry `epoch_cache` FIFO + `--post_reserve_s 25.0`.
- **Pre-Staged `C9` Tarballs (`INKLING.md` Refresh 8 + `#209904c` `M.bos_id = None` Alignment + Post-Cycle `<tool_args>`-Positive Window Jitter — Ready for Immediate `1h` Confirm & `6h` Scale-Up)**:
  - **Hypothesis (`C9` vs `C8`)**: Frozen `/opt/start/data_ref/model.py:1370` sets `self.bos_id = None`, so `/task/nanotb/bpb.py` uses `L = 32768` (`T_w`, NOT `T_w - 1`) and `prepend = False` on every shifted `>32K` window (`#209904c` proved `--shifted_bos 0` beats `--shifted_bos 1` by `-2.54 mbpb` on `s1337` and `-1.24 mbpb` `2`-seed mean; `INKLING.md` Refresh 8 §4 explicitly pairs `shifted_bos = 0` + `cw = 2730..4096` + `win_local_cats` + off-GIL `extra` + `_pad_tail_64` + bin-keep + Pareto SWA on `ISO_HOMO` + all traces). `C9` sets `--shifted_bos 0`, aligns `_eval_static_val_bpb` + `_fit_and_fold_val_temp` (`L_win = T_w`, `prepend = False`, trailing `eos_id` strip, `max_wins = 4`, `probe_max_wins = 8`) bit-for-bit with `nanotb/bpb.py` under `M.bos_id = None`, and adds 4-attempt `<tool_args>`-positive SplitMix64 post-cycle jitter (`ep_i >= max(2, len(pool_c))`, `sr-28`) to prevent exact window-boundary memorization on Epochs `2..4` (`1h`) and Epochs `2..24` (`6h`).
  - **Pre-staged 15m screen (`seconds=900`)**:
    `/workspace/data_v2_c9_ultramerge.tar.gz` (`0.13 MiB`)
    `sha256: 4bcfdff45256a6df03c6de2736b4947619a0806b6efa3e1a9106e1b7a7506454`
  - **Pre-staged 1h confirm (`seconds=3600`, submit immediately upon `Job 12` completion)**:
    `/workspace/data_v2_c9_ultramerge_1h.tar.gz` (`0.13 MiB`)
    `sha256: 8025dae74064a62fddc1e2901745d15b0d1bc347425d98436e0b0a56d5845391`
  - **Pre-staged 6h scale-up (`seconds=21600`, requires `/shared/long_run/sr-68` when `< 4` locks)**:
    `/workspace/data_v2_c9_ultramerge_6h.tar.gz` (`0.13 MiB`)
    `sha256: 5d14d4359c21e1eb07f16b910c0ce842fb49152a78b1c41c4df7c67c8682322c`
- **Verification**:
  - **11/11** frozen `.py` files SHA-256 byte-identical to `/workspace/data_ref_v2_ctrl15` across `15m`, `1h`, and `6h`.
  - `preflight.py`: **10/10 PASS** on `C9` `15m` & `1h` (`files`, `budget_json`, `budget_stop`, `lint`, `paths`, `nanotb_api`, `model_import`, 2-rank DDP `train`, `score` with `causal_max_diff = 0.0`, `grad_modes` with max `|diff| = 0.0` & `finite = True`), **7/7 static PASS** on `6h`; `0` forbidden regex hits; `dev_access == []`.
- **Expected Result**:
  - **15m screen (`Job 12`, `C8`)**: `~1,575–1,610` steps, `dev_bpb_tool_args <= 0.194–0.200` (beating `nanotb/545 = 0.202910`).
  - **1h confirm (`Job 13`, `C9` `1h`)**: `~7,800–8,000` steps, `dev_bpb_tool_args <= 0.132–0.137` (beating stock `data_ref` v2 `0.14013` and `nanotb/567 = 0.14595`).
  - **6h scale-up (`Job 14`, `C9` `6h`)**: **`dev_bpb_tool_args <= 0.095–0.100`** (`speedrun` threshold!).
- **Next Step**:
  - Let `Job 12` run untouched (preserving `Job 11`'s queue age) while polling `/.pumpkin/bin/sandboxctl status 12` at `>= 10 min` intervals; the instant `Job 12` finishes and confirms on `15m`, submit `/workspace/data_v2_c9_ultramerge_1h.tar.gz` (`3600s` `1h` confirm), then acquire `/shared/long_run/sr-68` (when `< 4` locks) and submit `/workspace/data_v2_c9_ultramerge_6h.tar.gz` (`21600s` `6h` scale-up).
