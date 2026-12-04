# sr-68 C11 UltraMerge (`data_v2_c11_ultramerge_6h`) — DATA + TOKENIZER Track on Frozen `/opt/start/data_ref` v2

## Lineage & Frozen Architecture Compliance
- **Frozen Model Trunk**: 11/11 non-data `.py` files (`cuda_kernels.py`, `eval_utils.py`, `inkling_attn_fused.py`, `inkling_attnres_v2.py`, `inkling_ckpt.py`, `inkling_sconv.py`, `inkling_static_sconv.py`, `lexical.py`, `model.py`, `optim_zero1.py`, `source_bytes.py`) are **100% SHA-256 identical** to `/opt/start/data_ref/` (`12L x 1024D`, `228.22M` params).
- **Modified Files**: Only `train.py`, `extra_stream.py`, `budget.json`, and `README.md`.

## Key Data, Tokenizer & Pipeline Innovations
1. **Horizon-Adaptive Unified Codebase (`--target_train_wall 0.0`, `seconds = 21600`, `test_time_adaptation = false`)**:
   - Single byte-identical `train.py` + `extra_stream.py` adapts cleanly to `budget.json` with single-model calibrated `score_reserve_s = 85.0s` + `post_reserve_s = 15.5s` (`100.5s` total margin vs `~52s` actual post-train + Dev score).
2. **`ISO_SNAKE_QFIX_PAT` (`nanotb/612`) + Compile-Away `_punctlex_surface_rows` (`nanotb/619`) + 12-Slot `SystemBodyMacro`**:
   - Replaces `ISO_HOMO_COPY_BPE_PAT` with `ISO_SNAKE_QFIX_PAT` (`-15.18 mbpb` raw / `-3.63 mbpb` pure per-step gain, `-17.4%` faster Dev `score_seconds`), unifying snake_case identifiers and stripping leading `"` delimiters from JSON keys/strings.
   - Computes `_punctlex_surface_rows` (`P^2 == P`, `fold_diff == 0.0`, `0.000s` eval cost) directly inside `train.py` so `.attr`, `/path`, `-flag`, `:val`, and space-prefixed operators share DualSurface `(lemma, pre3, suf3)` slices before folding away bit-exactly into `embed.weight` / `lm_head.weight` at save time.
   - Compresses up to 12 frequent system prompt headers (`sys_counts.most_common(12)`) into exact-roundtrip macro IDs alongside `32,768`-vocab `CopyTikTok` BPE (`max_token_bytes = 48`).
3. **De-Confounded `cw = T//12` (`--dual_cw 0`) + Orphan Copy Promotion (`win_copy_fix = 1`) + 9-Cand Hyperball SWA/EMA + `bpb.py`-Exact Val Alignment**:
   - Masks `[0, T//12) -> 0` and supervises all 9 categories across `[T//12, T)` (`--dual_cw 0`).
   - Promotes orphan `cat == 7 -> 6` (`w_args_copy -> w_args_synth`) on all left-cropped windows across primary `assemble_and_tag_bin_fast`, validation windows, and `ExtraWindowStream`.
   - Evaluates the full 9-candidate Hyperball spherical SWA/EMA pool (`final`, `swa`, `swa_sph`, `swa_sph07`, `swa_sph05`, `swa_late`, `ema_fast`, `ema_slow_sph075`, `blend_swa_ema`, `blend_swa_ema_sph`) supported natively by `optim_zero1.py`.
   - Preserves `resolved == 1` priority & shuffle in `val_doc_ids` and strips trailing cached `ctok.eos_id` (`max_wins = 4`) in `_eval_static_val_bpb` and `_fit_and_fold_val_temp` for 100% `nanotb/bpb.py` alignment.
4. **Single-Pass `pyarrow` C++ SIMD `AsyncMetadataScanner` + `1.67x` Faster 1-Gather `SB.pc.take` Extra Tagger**:
   - Uses single-pass `pyarrow.input_stream` (`8 MiB` C++ SIMD gzip + `itertools.chain` zero-reopen header scan) and upgrades `ExtraWindowStream._WorkerTagger` with 1-gather `pyarrow.compute.take` + `64KB` L1 `pres2` prefilter (`1.67x` faster on 48K SWE sessions, 100% bit-exact 7-category parity).
5. **`<tool_args>`-Positive Window Filtering + Post-Cycle SplitMix64 Jitter (`6h` Scale-Up)**:
   - Deterministically cycles verified `<tool_args>`-positive windows in early epochs and switches to `<tool_args>`-verified SplitMix64 jittered windows once `ep_i >= max(2, len(pool_c))` at `6h` to prevent multi-epoch memorization, with bounded `epoch_cache <= 12` FIFO eviction.
