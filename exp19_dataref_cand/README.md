# `sr-26/exp18-dataref-v2` — Unified Data Track v2 Multi-Horizon Frontier (`15m` / `1h` / `6h`)

- **Base trunk (`11/11` frozen `.py` SHA-256 byte-identical to `/opt/start/data_ref`)**:
  - 12L `Inkling 2 Mini` (`D=1024`, `228.2M` params, `--ensemble 1`, `--wsd_decay 0.78`).
- **Data-only recipe (`train.py`, `extra_stream.py`)**:
  1. **`singleton48` + Horizon-Adaptive `sr37` Sampler (`nanotb/575` = `0.189870`, `nanotb/580` = `0.135668`)**:
     - Prioritizes singleton `resolved == 1` repositories in `GoldenEpochResampler` (`always_list` +48), `tok_fit_docs = 4200` + up to 12 `SystemBodyMacro` templates, `horizon_wide64 = 1` (`rho < 0.62` at `15m` -> `(0.64, 0.48, 0.22, 0.25)`; `1h` and `6h` automatically preserve `(0.75, 0.50, 0.16, 0.22)`), and `blend_swa_ema` + `clock_post_warm`.
  2. **Exact In-Window Orphan-Copy Promotion (`win_copy_fix=1`, `#8168047`, `nanotb/572` / `nanotb/588`)**:
     - `_retag_left_cropped_c7` across both `train.py` (`assemble_and_tag_bin_fast`) and `extra_stream.py` (`_mp_worker_main` + fallback thread): upgrades `cat == 7 -> 6` (`0.96 -> 1.24`, `HomoConj` off) when a left-cropped window (`off > 0`) contains no prior canonical 2-gram antecedent (`first_q >= i_arg`), while preserving `100%` of forward `cat == 8` copy-source antecedents (`0` extra disk/RAM bytes).
  3. **Cropped-Window `[T//12, T//4)` `<tool_args>`-Only Warmup Mask (`arg_only_warmup=1`, `#fa45473`)**:
     - Across all 21 sources (`train.py` + `extra_stream.py`), masks `[0, sf)` (`sf = T // 12 = 2730`), supervises only `<tool_args>` (`cat 6 | 7`) in `[sf, T // 4)` (`[2730, 8192)`), and supervises all 9 categories in `[T // 4, T)`.
  4. **Multi-Epoch Post-Cycle `<tool_args>`-Positive Window Jitter (`post_cycle_jitter=1`) + `AsyncTokenizerFitter` (`_extra_disc.pkl` reuse)**:
     - Deduplicates candidate windows on `> T` sessions (`ep 0..1` bit-identical to `b07`/`exp20`) and applies `<tool_args>`-verified SplitMix64 interior jitter for `ep >= max(2, len(pool_c))` (`6h` ~15–20 primary passes), while overlapping `auto_discover_subsets` + `fit_copy_tokenizer` behind `_run_early_gpu_preflight`.
