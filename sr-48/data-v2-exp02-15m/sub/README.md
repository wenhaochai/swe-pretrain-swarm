# sr-48/data-v2-exp02-15m — Data Track v2 (Frozen 12L Single-Pass Inkling 2 Mini)

11/11 non-data `.py` files are SHA-256 byte-identical to `/opt/start/data_ref` (v2). Only `train.py` and `extra_stream.py` are modified (`budget.json` = 900s / 3600s).

## Causal Synthesis of 15m Data Track v2 Frontier + `_idcore_surface_rows`
1. **`#1` Per-Step Supervision (`nanotb/605` `0.18979` + `nanotb/575` `0.18987` + CRN `A0` `1.7495`/`1.7157`)**:
   - `dual_cw_active = False` and `warm = min(max(0, int(ctx_warmup)), T // 4)` (`[0, 2730)` pure context warmup, `[2730, L)` native 9-category supervision).
   - No uncalibrated `_retag_left_cropped_c7` (`c7 -> c6` retagging disabled in `train.py` and `extra_stream.py`, matching `nanotb/575` & `nanotb/605` and avoiding `-8.04 mbpb` unseen-repo CRN regression).
   - `sys_counts.most_common(4)` in `SystemBodyMacro` (`4200` fit docs) so BPE training chunks retain rare/unseen system-prompt XML schemas.
2. **`#1` Throughput Engine (`nanotb/602` `1,751+` steps in `<900s`)**:
   - Per-rank isolated `AsyncCorpusPrep` (`--_cpu_prep_worker`) overlapping `fit_copy_tokenizer` + 8-rank `retok + pretag + (prompt_hash, sess_hash)` behind `_run_early_gpu_preflight` (`wait_after_pf ≈ 0s`), plus raw-DEFLATE + C++ `pyarrow` `extra_stream.py` and `eos`-stripped calibration windows.
3. **Compile-Away Delimiter-Stripped Identifier `DualSurface` (`_idcore_surface_rows` in `train.py`)**:
   - Strips leading/trailing ASCII code delimiters (`.,/:;!?()[]{}<>='"+-*&|^~@$#`\r\n\t\\`, excluding space so `cat -n` gutter line numbers never collide with integer literals) when building shared `[D/2:D]` `DualSurface` lookup rows (`surf_rows_all`), rescuing ~19.6% of `V=32,768` subwords and folding away bit-exactly (`diff = 0.0`) via `LEX.fold_surface_rows_` at checkpoint save (`11/11` frozen `.py` files untouched).
