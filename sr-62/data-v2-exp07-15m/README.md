# sr-62/data-v2-exp07-15m — Data Track v2 (Frozen 12L Single-Pass Inkling 2 Mini)

11/11 non-data `.py` files are SHA256-identical to `/opt/start/data_ref/` (v2). Only `train.py` and `extra_stream.py` are modified (`budget.json` = 900s).

## Unified 8xH100 Data-Track v2 Stack (`exp07`)
1. **Full 9-Category `[T//12, L)` Supervision + Window-Causal `cat 7 -> cat 6` Orphan Copy Promotion (`_promote_window_false_copies_np`)**:
   - Restores full 9-category `[2730, 32768)` supervision on left-cropped `>T` windows (`nanotb/575 = 0.189870` beat `[2730, 8192)` args-only `nanotb/565 = 0.197367` by `-7.50 mbpb` at identical step count).
   - Promotes orphan `cat 7` (`args_copy`, weight `0.96`) -> `cat 6` (`args_synth`, weight `1.24`) on left-cropped windows (`a_lo > offs[s_idx, 0]` in `train.py` across all 4 `StageLoader` stages; `off > 0` in `extra_stream.py`) whenever no canonicalized bigram antecedent exists inside `[0, p - 1)` via a reusable 64 KB L1 `pres2_buf` (`uint8[65536]`) hash prefilter (`O(U)` sparse reset, credits `sr-24 b09`).
2. **Singleton-Repo Preservation (`--holdout_docs 48` + `<=45%` `rc==1` Cap) & `NANOTB_TRAIN_SECONDS` Fix**:
   - Caps unseen singleton (`rc == 1`) holdout draw at `<= 45%` (`eff_k = min(k_holdout, max(32, int(0.45 * len(singletons))))`), keeping `+32` rare `resolved == 1` singleton repos in `GoldenEpochResampler.always_list` (`force_one_per_repo=True`) while `48` holdout docs (`6 docs/GPU`) cuts post-loop eval wall by `~40%`.
   - Fixes `horizon_wide64` budget detection to read `NANOTB_TRAIN_SECONDS` (set by `/task/nanotb/clock.py`) and `budget.json`, activating `wide64` (`0.64/0.48/0.22/0.25`) on `15m` (`900s`) and reverting to `0.75/0.50/0.16/0.22` on `60m` (`3600s`).
3. **Tokenizer + Single-Pass Metadata + `/tmp`-Isolated Overlapped `--fit-tok-json`**:
   - Stock `ISO_HOMO_COPY_BPE_PAT` (`V=32,768`, `--tok_fit_docs 4200`, `sys_counts.most_common(12)` with `n >= 4`), single-pass `itertools.chain` `sessions.jsonl.gz` metadata streaming, and `/tmp`-isolated `LOCAL_RANK` overlapped `--fit-tok-json` (`0.0s` extra wall, credits `sr-52 nanotb/572`).
4. **Val Order + `eos_id`-Exact Eval + 10-Candidate Spherical SWA/EMA + Tight Safe Reserves**:
   - Preserves `resolved == 1`-first shuffled `h_shuf` order (`val_doc_ids`), `nanotb/bpb.py`-exact trailing `eos_id` strip (`max_wins=4`), 10-candidate spherical SWA/EMA (`swa_sph`, `swa_sph07`, `swa_sph05`, `swa`, `swa_late_sph`, `swa_late`, `ema_slow_sph`, `ema_slow_sph075`, `ema_fast`, `blend_swa_ema`), duplicate tail-window skip + post-cycle SplitMix64 window jitter, and `score_reserve_s=55.0` + `post_reserve_s=18.0` (`~1,715+` steps in `~895s <= 900s`).
