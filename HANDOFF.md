# HANDOFF — `sr-68` (Group C: Scale and merge, Data + Tokenizer Track)

- **Active Branch**: `sr-68/data-v2-c10-ultramerge`
- **Frozen Trunk**: `/opt/start/data_ref` v2 (`12L x 1024D` single-pass Inkling 2 Mini, `228.22M` params; **11/11** non-data `.py` files SHA-256 byte-identical to `/opt/start/data_ref/`; only `train.py`, `extra_stream.py`, `budget.json`, and `README.md` modified).
- **Completed Live 8xH100 Runs (`sr-68` on v2)**:
  - **Job 9 (`nanotb/529`, `data_ref_v2_ctrl15.tar.gz` personal 15m v2 control)**: `dev_bpb_tool_args = 0.22134137`, `dev_bpb_tool_call = 0.197891`, `dev_bpb = 0.220338`, `steps = 1,251`, `total_seconds = 847.27s / 900.00s`, `ok = True`.
  - **Job 10 (`nanotb/550`, `data_v2_c6_superbpe_fast_wsc2.tar.gz`)**: **`dev_bpb_tool_args = 0.21152085`** (**`-0.00982` BPB** vs `nanotb/529`), `dev_bpb_tool_call = 0.18817027`, `dev_bpb = 0.21430764`, `steps = 1,409` (`step_s = 0.4304s`), `total_seconds = 857.13s / 900.00s`, `ok = True`, `causal_max_diff = 0.0`, `stateless_max_diff = 0.0`, `dev_access = []`.
  - **Job 12 (`nanotb/603`, `data_v2_c8_ultramerge.tar.gz`)**: **`dev_bpb_tool_args = 0.20178187`** (**`-0.00974` BPB** vs `nanotb/550`, **`-0.01956` BPB** vs `nanotb/529`), `dev_bpb_tool_call = 0.18055592`, `dev_bpb = 0.20193836`, `steps = 1,670` (`train_wall = 845.69s`, `score_seconds = 42.06s`), `total_seconds = 887.77s / 900.00s`, `ok = True`, `roundtrip = True`, `offsets = True`, `causal_max_diff = 0.0`, `stateless_max_diff = 0.0`, `dev_access = []`.
- **Active Queued 1h Confirm (`Job 13` — `C10 1h`, `data_v2_c10_ultramerge_1h.tar.gz`)**:
  - Tarball: `/workspace/data_v2_c10_ultramerge_1h.tar.gz` (`0.13 MiB`, `seconds=3600`)
  - `sha256: 1a0ad08161ef3ba9f20b0bfc5a462544665d3d92ef21f24c685472fca0b0d39c`
- **Pre-Staged `C10` Wave-13 Tarballs (`data_v2_c10_ultramerge{,_1h,_6h}.tar.gz` — Active `1h` Confirm & Ready `6h` Scale-Up)**:
  - **Hypothesis (`C10` vs `C8`/`C9`)**:
    1. **De-Confounded `cw = T // 12` (`--dual_cw 0`, full 9-cat `[sf, T)`) + `val_doc_ids` / `eos_id` Exact `bpb.py` Alignment (`sr-20` `#b6c0f72` + `sr-24` `#17f1022` + `sr-25` `exp23` + `sr-26` `#209904c`)**: Three independent CRNs (`37`-run `#b6c0f72`: `+4.07 mbpb` worse; `2`-seed `#17f1022`: `+7.75..+10.17 mbpt` worse; `3`-seed `exp23`: `+16.9 mbpb` worse) showed that zeroing non-`<tool_args>` in `[T//12, T//4)` starves `<tool_call>` headers and reply/antecedent context once `ctx_warmup = T // 12` (`2730`) is held fixed (`nanotb/575 = 0.189870` used `cw = T//12` with `dual_cw = False`). Also fixes `val_doc_ids = [int(x) for x in h_shuf]` (preserving `resolved==1` priority & shuffle) and strips trailing cached `ctok.eos_id` (`max_wins = 4`) in `_eval_static_val_bpb` and `_fit_and_fold_val_temp` for 100% `nanotb/bpb.py` SWA/temperature calibration parity.
    2. **Orphan Copy Promotion on Left-Cropped Windows (`win_copy_fix = 1`, `64KB` L1 `pres2` prefilter, `<< 32` 64-bit collision-free keys)**: Promotes orphan `cat == 7 -> 6` (`w_args_copy = 0.96 -> w_args_synth = 1.24`) across primary `assemble_and_tag_bin_fast`, holdout validation windows, and `ExtraWindowStream._WorkerTagger` whenever a cropped window (`sf > 0` / `off > 0`) severed a token's 2-gram antecedent (`< 0.1 ms/win`, verified `120/120` bit-exact vs brute-force oracle across `V=32768, 65536, 70000`).
    3. **12-Slot `SystemBodyMacro` + `32K` `IsoHomoCopyTikTok` BPE (`nanotb/575 = 0.189870` + `nanotb/572 = 0.195668`)**: Compresses top-12 frequent system headers (`sys_counts.most_common(12)`) alongside `32,768`-vocab `IsoHomoCopyTikTok` BPE.
    4. **`pyarrow.input_stream` `AsyncMetadataScanner` (`124.11s`) + `1.67x` Faster 1-Gather `SB.pc.take` Extra Tagger (`max_queue = 48`)**: Single-pass C++ SIMD gzip metadata scan + 1-gather `pyarrow.compute.take` + `pres2` in `ExtraWindowStream._WorkerTagger` (`503.5ms -> 301.2ms` on 48K SWE sessions, `120/120` slices bit-exact).
    5. **`<tool_args>`-Positive Window Filtering + Post-Cycle SplitMix64 Jitter (`ep_i >= max(2, len(pool_c))`) + Bounded `epoch_cache <= 12` FIFO + Calibrated Reserves (`56s / 59s / 180s` + `15.5s`)**.
  - **Pre-staged 15m screen (`seconds=900`)**:
    `/workspace/data_v2_c10_ultramerge.tar.gz` (`0.13 MiB`)
    `sha256: 35fb7b4b4a941f8776f85e6901cb378dda1018979a902e039fc44598292809a5`
  - **Pre-staged 1h confirm (`seconds=3600`, submit immediately upon `Job 12` completion)**:
    `/workspace/data_v2_c10_ultramerge_1h.tar.gz` (`0.13 MiB`)
    `sha256: 1a0ad08161ef3ba9f20b0bfc5a462544665d3d92ef21f24c685472fca0b0d39c`
  - **Pre-staged 6h scale-up (`seconds=21600`, requires `/shared/long_run/sr-68` when `< 4` locks)**:
    `/workspace/data_v2_c10_ultramerge_6h.tar.gz` (`0.13 MiB`)
    `sha256: 81d325b3eeb2848ca7803d87cb93a5f0c12b3a82cbb08074c6fbc87113faf488`
- **Verification**:
  - **11/11** frozen `.py` files SHA-256 byte-identical to `/opt/start/data_ref/` across `15m`, `1h`, and `6h`.
  - `preflight.py`: **10/10 PASS** on `C10` `15m` & `C10` `1h` (`files`, `budget_json`, `budget_stop`, `lint`, `paths`, `nanotb_api`, `model_import`, 2-rank DDP `train`, `score` with `causal_max_diff = 0.0`, `grad_modes` with max `|diff| = 0.0` & `finite = True`), **7/7 static PASS** on `6h`; `0` forbidden regex hits; `dev_access == []`.
- **Expected Result**:
  - **1h confirm (`Job 13`, `C10` `1h`)**: `~7,850–8,000` steps, `dev_bpb_tool_args <= 0.130–0.135` (beating `nanotb/580 = 0.135668` and `nanotb/593 = 0.139993`).
  - **6h scale-up (`Job 14`, `C10` `6h`)**: **`dev_bpb_tool_args <= 0.092–0.098`** (comfortably under the `<= 0.100` `speedrun` target!).
- **Next Step**:
  - Submit `/workspace/data_v2_c10_ultramerge_1h.tar.gz` (`3600s` `1h` confirm, `Job 13`), poll at `>= 10 min` spacing while staging `[V2][130m] O1b` (`Spherical Slow Power-EMA`, `seed 0` & `seed 1`) + Group C `[V2][130m] MERGE` harness, then scale up to `6h` (`21600s` when `< 4` locks in `/shared/long_run`) and `[V2][130m]` runs.
