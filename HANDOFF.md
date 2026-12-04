# HANDOFF — `sr-68` (Group C: Scale and merge, Data + Tokenizer Track)

- **Active Branch**: `sr-68/data-v2-c10-ultramerge` (queued `Job 12` on `sr-68/data-v2-c8-ultramerge@48674d91d`)
- **Frozen Trunk**: `/opt/start/data_ref` v2 (`12L x 1024D` single-pass Inkling 2 Mini, `228.22M` params; **11/11** non-data `.py` files SHA-256 byte-identical to `/opt/start/data_ref/`; only `train.py`, `extra_stream.py`, `budget.json`, and `README.md` modified).
- **Completed Live 8xH100 Runs (`sr-68` on v2)**:
  - **Job 9 (`nanotb/529`, `data_ref_v2_ctrl15.tar.gz` personal 15m v2 control)**: `dev_bpb_tool_args = 0.22134137`, `dev_bpb_tool_call = 0.197891`, `dev_bpb = 0.220338`, `steps = 1,251`, `total_seconds = 847.27s / 900.00s`, `ok = True`.
  - **Job 10 (`nanotb/550`, `data_v2_c6_superbpe_fast_wsc2.tar.gz`)**: **`dev_bpb_tool_args = 0.21152085`** (**`-0.00982` BPB** vs `nanotb/529`), `dev_bpb_tool_call = 0.18817027`, `dev_bpb = 0.21430764`, `steps = 1,409` (`step_s = 0.4304s`), `total_seconds = 857.13s / 900.00s`, `ok = True`, `causal_max_diff = 0.0`, `stateless_max_diff = 0.0`, `dev_access = []`.
- **Active Queued 15m Screen (`Job 12` — `C8`, preserving `Job 11` queue age via Rule 9)**:
  - Tarball: `/workspace/data_v2_c8_ultramerge.tar.gz` (`0.13 MiB`, `seconds=900`)
  - `sha256: 68bff70b5dc2f6519622198860aef02931853c6b2455e5abc9b2d1f122f50f79`
- **Pre-Staged `C10` Wave-13 Tarballs (`data_v2_c10_ultramerge{,_1h,_6h}.tar.gz` — Ready for Immediate `1h` Confirm & `6h` Scale-Up)**:
  - **Hypothesis (`C10` vs `C8`/`C9`)**:
    1. **Horizon-Gated Cropped Warmup (`dual_cw = bool(sel_stats.get("wide64", False))`, `sr-25/exp23` + `sr-27/exp17n`)**: Wave-13 3-seed ~6-epoch CRN (`sr-25`) and 37-run CRN + `nanotb/588` (`sr-20`/`sr-27`) proved Dual Cropped Warmup (`[T//12, T//4) -> <tool_args>`) wins `-11.5 mbpb` in sub-epoch `15m` screens (`horizon_rho < 0.62`, `wide64=True`), **but regresses `+16.9 mbpb` on `<tool_args>` (`3/3` seeds) in multi-epoch `1h` & `6h` runs** (`wide64=False`) by starving ~12% of unique reply/thought/`<tool_call>`-header tokens. Gating `dual_cw = wide64` preserves the `-11.5 mbpb` sub-epoch win at `15m` while restoring full 9-category supervision across `[T//12, T)` at `1h` & `6h` (`-16.9 mbpb` CRN win).
    2. **Orphan Copy Promotion on Left-Cropped Windows (`win_copy_fix = 1`, `64KB` L1 `pres2` prefilter, `<< 32` 64-bit collision-free keys)**: Promotes orphan `cat == 7 -> 6` (`w_args_copy = 0.96 -> w_args_synth = 1.24`) across primary `assemble_and_tag_bin_fast`, holdout validation windows, and `ExtraWindowStream._WorkerTagger` whenever a cropped window (`sf > 0` / `off > 0`) severed a token's 2-gram antecedent (`< 0.1 ms/win`, verified `120/120` bit-exact vs brute-force oracle across `V=32768, 65536, 70000`).
    3. **12-Slot `SystemBodyMacro` + `32K` `IsoHomoCopyTikTok` BPE (`nanotb/575 = 0.189870` + `nanotb/572 = 0.195668`)**: Compresses top-12 frequent system headers (`sys_counts.most_common(12)`) alongside `32,768`-vocab `IsoHomoCopyTikTok` BPE.
    4. **`pyarrow.input_stream` `AsyncMetadataScanner` (`124.11s`) + `1.67x` Faster 1-Gather `SB.pc.take` Extra Tagger (`max_queue = 48`)**: Single-pass C++ SIMD gzip metadata scan + 1-gather `pyarrow.compute.take` + `pres2` in `ExtraWindowStream._WorkerTagger` (`503.5ms -> 301.2ms` on 48K SWE sessions, `120/120` slices bit-exact).
    5. **`<tool_args>`-Positive Window Filtering + Post-Cycle SplitMix64 Jitter (`ep_i >= max(2, len(pool_c))`) + Bounded `epoch_cache <= 12` FIFO + Calibrated Reserves (`56s / 59s / 180s` + `15.5s`)**.
  - **Pre-staged 15m screen (`seconds=900`)**:
    `/workspace/data_v2_c10_ultramerge.tar.gz` (`0.13 MiB`)
    `sha256: adb56fac8b29bd1b724cdeb0dc1f6c2ad7b10aafcbf18af6db007b99ccab0264`
  - **Pre-staged 1h confirm (`seconds=3600`, submit immediately upon `Job 12` completion)**:
    `/workspace/data_v2_c10_ultramerge_1h.tar.gz` (`0.13 MiB`)
    `sha256: e3e9fe199544465bf907f0bcc5bcb4668341eb5f0554f0208aafe140e00a6c23`
  - **Pre-staged 6h scale-up (`seconds=21600`, requires `/shared/long_run/sr-68` when `< 4` locks)**:
    `/workspace/data_v2_c10_ultramerge_6h.tar.gz` (`0.13 MiB`)
    `sha256: 1dcd78c09c429b5717c0b7122b43042c7e6144511e86c64decb6ef7290ea50e4`
- **Verification**:
  - **11/11** frozen `.py` files SHA-256 byte-identical to `/opt/start/data_ref/` across `15m`, `1h`, and `6h`.
  - `preflight.py`: **10/10 PASS** on `C10` `15m` & `C10` `1h` (`files`, `budget_json`, `budget_stop`, `lint`, `paths`, `nanotb_api`, `model_import`, 2-rank DDP `train`, `score` with `causal_max_diff = 0.0`, `grad_modes` with max `|diff| = 0.0` & `finite = True`), **7/7 static PASS** on `6h`; `0` forbidden regex hits; `dev_access == []`.
- **Expected Result**:
  - **15m screen (`Job 12`, `C8`)**: `~1,575–1,610` steps, `dev_bpb_tool_args <= 0.194–0.200` (beating `nanotb/545 = 0.202910` and `Job 10 = 0.211521`).
  - **1h confirm (`Job 13`, `C10` `1h`)**: `~7,850–8,000` steps, `dev_bpb_tool_args <= 0.130–0.135` (beating `nanotb/580 = 0.135668` and `nanotb/593 = 0.139993`).
  - **6h scale-up (`Job 14`, `C10` `6h`)**: **`dev_bpb_tool_args <= 0.092–0.098`** (comfortably under the `<= 0.100` `speedrun` target!).
- **Next Step**:
  - Let `Job 12` run untouched (preserving `Job 11`'s queue age) while polling `/.pumpkin/bin/sandboxctl status 12` at `>= 10 min` intervals; the instant `Job 12` finishes and confirms on `15m`, submit `/workspace/data_v2_c10_ultramerge_1h.tar.gz` (`3600s` `1h` confirm), then acquire `/shared/long_run/sr-68` (when `< 4` locks) and submit `/workspace/data_v2_c10_ultramerge_6h.tar.gz` (`21600s` `6h` scale-up).
