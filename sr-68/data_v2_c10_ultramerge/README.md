# sr-68 C10 UltraMerge (`data_v2_c10_ultramerge`) — DATA + TOKENIZER Track on Frozen `/opt/start/data_ref` v2

## Lineage & Frozen Architecture Compliance
- **Frozen Model Trunk**: 11/11 non-data `.py` files (`cuda_kernels.py`, `eval_utils.py`, `inkling_attn_fused.py`, `inkling_attnres_v2.py`, `inkling_ckpt.py`, `inkling_sconv.py`, `inkling_static_sconv.py`, `lexical.py`, `model.py`, `optim_zero1.py`, `source_bytes.py`) are **100% SHA-256 identical** to `/opt/start/data_ref/` (`12L x 1024D`, `228.22M` params).
- **Modified Files**: Only `train.py`, `extra_stream.py`, `budget.json`, and `README.md`.

## Key Data, Tokenizer & Pipeline Innovations
1. **Horizon-Adaptive Unified Codebase (`--target_train_wall 0.0`)**:
   - Single byte-identical `train.py` + `extra_stream.py` adapts cleanly to `budget.json` (`900s` 15m screen, `3600s` 1h confirm, `21600s` 6h scale-up) with calibrated score/post reserves (`56s / 59s / 180s` + `15.5s`).
2. **De-Confounded `cw = T//12` (`--dual_cw 0`) + Orphan Copy Promotion (`win_copy_fix = 1`) + `bpb.py`-Exact Val Alignment**:
   - Masks `[0, T//12) -> 0` and supervises all 9 categories across `[T//12, T)` (`--dual_cw 0`, avoiding the `+4.1..+16.9 mbpb` `<tool_args>`-only warmup starvation across 3 independent CRNs).
   - On all left-cropped windows (`sf > 0` / `off > 0`) across primary `assemble_and_tag_bin_fast`, validation windows, and `ExtraWindowStream`, promotes orphan `cat == 7 -> 6` (`w_args_copy -> w_args_synth`) when the 2-gram antecedent was cropped out of the window (`64KB` L1 `pres2` prefilter, `< 0.1 ms/win`).
   - Preserves `resolved == 1` priority & shuffle in `val_doc_ids` (`[int(x) for x in h_shuf]`) and strips trailing cached `ctok.eos_id` (`max_wins = 4`) in `_eval_static_val_bpb` and `_fit_and_fold_val_temp` for 100% `nanotb/bpb.py` alignment.
3. **12-Slot `SystemBodyMacro` + `IsoHomoCopyTikTok` `32K` BPE Tokenizer (`sr-25` + `sr-42`)**:
   - Compresses up to 12 frequent system prompt headers (`sys_counts.most_common(12)`) into exact-roundtrip macro IDs alongside `32,768`-vocab `IsoHomoCopyTikTok` BPE (`max_token_bytes = 48`).
4. **Single-Pass `pyarrow` C++ SIMD `AsyncMetadataScanner` + `1.67x` Faster 1-Gather `SB.pc.take` Extra Tagger**:
   - Uses single-pass `pyarrow.input_stream` (`8 MiB` C++ SIMD gzip + `itertools.chain` zero-reopen header scan) and upgrades `ExtraWindowStream._WorkerTagger` with 1-gather `pyarrow.compute.take` + `64KB` L1 `pres2` prefilter (`1.67x` faster on 48K SWE sessions, 100% bit-exact 7-category parity across `120/120` multi-turn slices, `max_queue = 48`).
5. **`<tool_args>`-Positive Window Filtering + Post-Cycle SplitMix64 Jitter (`6h` Scale-Up)**:
   - Deterministically cycles verified `<tool_args>`-positive windows in early epochs (`15m`/`1h`) and switches to `<tool_args>`-verified SplitMix64 jittered windows once `ep_i >= max(2, len(pool_c))` at `6h` to prevent multi-epoch memorization, with bounded `epoch_cache <= 12` FIFO eviction.
