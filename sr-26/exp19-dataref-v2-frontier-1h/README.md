# `sr-26/exp19-dataref-v2-frontier-1h` — Data Track v2 `1h` Frontier (`tok_fit_docs=2800` + `D5` `[T//12, T//8)` `<tool_args>`-Only Warmup + `win_copy_fix=1`)

- **Base trunk (`11/11` frozen `.py` SHA-256 byte-identical to `/opt/start/data_ref`)**:
  - 12L `Inkling 2 Mini` (`D=1024`, `228.2M` params, `--ensemble 1`, `--wsd_decay 0.78`, `budget.json`: `{"seconds": 3600, "test_time_adaptation": false}`).
- **Strictly Rule-2 DATA-Only Recipe (`train.py`, `extra_stream.py` — only 2 diffs vs `exp18` `nanotb/630 = 0.137153`)**:
  1. **Repo-Stratified Fast BPE `tok_fit_docs = 2800` (`4200 -> 2800`)**:
     - Line-by-line diff of `nanotb/610` (`0.135640`) & `nanotb/580` (`0.135668`) vs `nanotb/630` (`0.137153`) isolated `tok_fit_docs = 2800` (`-1.513 mbpb` at `1h`, also used in `/opt/start/mainline/v1_130m/data_prep.py:287`), preserving `+12.6%` more `cat -n` gutter conjugate pairs (`546` vs `485`), `17.8%` vs `14.3%` unique-repo share, and `10.9%` vs `9.5%` `<tool_call>` oversampling.
  2. **`D5`-Aligned Cropped-Window `[T//12, T//8)` `<tool_args>`-Only Warmup Mask (`arg_only_warmup=1`, `[2730, 4096)`)**:
     - Across all 21 sources (`train.py` + `extra_stream.py`), masks `[0, sf)` (`sf = T // 12 = 2730`), supervises only `<tool_args>` (`cat 6 | 7`) in `[sf, T // 8)` (`[2730, 4096)`, matching `nanotb/627 = 0.150518`, `-1.638 mbpb` at `130M`), and supervises all 9 categories in `[T // 8, T)`.
  3. **Retained Proven Data Track v2 Core**:
     - `singleton48` + `wide75` (`0.75, 0.50, 0.16, 0.22`), `win_copy_fix=1` (`cat 7 -> 6` preserving `100%` of forward `cat == 8`, vs `nanotb/635` `+1.533 mbpb` harm when demoting `cat 8 -> 0/3`), `post_cycle_jitter=1`, `swa_sph05` / `blend_swa_ema`, `eos_id`-strip eval/temp-cal, and `AsyncMetadataScanner` + `AsyncTokenizerFitter`.
