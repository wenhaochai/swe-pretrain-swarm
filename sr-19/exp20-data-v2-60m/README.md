# sr-19/exp20-data-v2-60m (60m Confirmation Twin): Singleton-45% Holdout48 + AsyncTok4200 + 6-Arm SWA/EMA + Pipelined PyArrow Scanner + Left-Crop Causal Retagging on Frozen `data_ref` v2

All 11 non-data `.py` files (`model.py`, `optim_zero1.py`, `cuda_kernels.py`, `eval_utils.py`, `inkling_attn_fused.py`, `inkling_attnres_v2.py`, `inkling_ckpt.py`, `inkling_sconv.py`, `inkling_static_sconv.py`, `lexical.py`, `source_bytes.py`) are 100% SHA-256 byte-for-byte identical to `/opt/start/data_ref` v2 (`model.py` sha256 `45ddb48bb88df1936218d9837157cab838a7b3ec556167609c84c1a614cb10fd`). Only `train.py`, `extra_stream.py`, and `budget.json` are modified.

## Synthesis & Upgrades over `nanotb/575` (`0.189870`) and `exp19-data-v2`
1. **Singleton-45% `holdout_docs = 48` + 6-Arm `blend_swa_ema` Selector (`sr-25@0a67376d`, `0.189870` @ `1,727` steps)**:
   - Caps singleton-repo holdout draw at `<= 45%` (`eff_k = min(k_holdout, max(32, int(0.45 * len(singletons))))`), restoring `+32` rare singleton `resolved=1` repos (`60.3%` vs `33.9%`) into `always_list` training while shrinking post-loop 6-arm SWA/EMA eval wall by ~40%.
2. **Overlapped `AsyncTokenizerFitter(tok_fit_docs=4200, discover_extra=True)` + 12-Slot Lossless `SystemBodyMacro`**:
   - Fits `V=16,384` vocabulary + 12 recurring static `>=128`-char system-body macros (`most_common(12)`, `n >= 4`, with explicit roundtrip/offset check) completely behind `_run_early_gpu_preflight` (`~52 s`).
3. **2-Thread Pipelined C++ `pyarrow.input_stream` (`8 MB` SIMD `zlib-ng`/`isal`) Metadata & Extra-Stream Reader (`29.20 s` vs `58.59 s` Python `zlib`)**:
   - Warm-cache benchmarked on all `48,035` `/data/train/sessions.jsonl.gz` trajectories: C++ `pyarrow.input_stream` + single-open `pending_chunks` completes in `29.20 s` (`2.0x` faster than Python scalar `-zlib.MAX_WBITS`), with automatic raw-DEFLATE fallback and plain uncompressed `.jsonl` direct streaming (`§1.2`).
4. **Pure Left-Crop `cat 7 -> 6` Causal Retagging (`_retag_left_cropped_c7`, Zero `cat 8` Demotion)**:
   - Avoids `--win_retag 2` right-crop `cat 8` demotion (`+3.21 mBPB` regression on `nanotb/574` vs `572`) while retaining causal `cat 7 -> 6` repair across `assemble_and_tag_bin_fast`, `ExtraWindowStream`, `_eval_static_val_bpb`, and `_fit_and_fold_val_temp`.
5. **Exact `LoadedModel.bos_id = None` Trailing-`eos_id` Calibration + `-5.0 s` Dead Post-Loop Elimination + Safe `clock.py` Budgets**:
   - Strips trailing `eos_id` on `bos_id = None` calibration windows; gates dead print-only `train_probe_docs` evals (`tbpb_final`, `tbpb_best`) behind `paired_mode`, saving `~5.0 s` post-loop GPU wall (`score_reserve_s = 54.0, post_reserve_s = 17.0` -> `~891 s <= 900.0 s` at 15m; `--target_train_wall = 3544.0` + `/opt/start/data_ref/budget.json` -> `~3589 s <= 3600.0 s` at 60m).
6. **Multi-Epoch Tail Dedup, `<tool_args>`-Positive SplitMix64 Jitter & `StageLoader.epoch_cache <= 8` (`sr-24/b08`)**.
