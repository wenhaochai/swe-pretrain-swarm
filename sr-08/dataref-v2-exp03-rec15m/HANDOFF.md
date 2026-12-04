# `sr-08/dataref-v2-exp03-rec15m` — Causal Error-and-Recovery Teacher Weighting (`#393a7cc`)

## 1. Frozen Trunk Compliance (`DATA_TRACK.md` v2)
- All 11 non-data Python trunk files (`cuda_kernels.py`, `eval_utils.py`, `inkling_attn_fused.py`, `inkling_attnres_v2.py`, `inkling_ckpt.py`, `inkling_sconv.py`, `inkling_static_sconv.py`, `lexical.py`, `model.py`, `optim_zero1.py`, `source_bytes.py`) are **100% SHA-256 byte-identical** to `/opt/start/data_ref/`.
- `budget.json`: `{"seconds": 900, "test_time_adaptation": false}` (`18d830b8b07c160a84ae630642ac83b7b1109f222f94d23d7d0ec42925885f7f`, matched to `nanotb/524` and `sr-08/dataref-v2-exp02-15m`).

## 2. Mechanism: Causal Error-and-Recovery Turn Tagging & Loss Weighting (`nanotb-host` `#393a7cc`)
- **Zero-Overhead Causal Forward State Machine (`ToolArgsTokenTagger` + `_LiteTagger`)**:
  - Scans `<|start_header_id|>tool<|end_header_id|>` (and `<tool_response>` user observations) strictly forward in time using `_is_failed_tool_response_bytes` (non-zero `[The command completed with exit code N.]`, `bash: ...: command not found`, `No replacement was performed`, `ERROR:\n`, Python/pytest/Rust/Go/C++ tracebacks & test failures).
  - Tags every subsequent assistant turn as **in-recovery** (`span_ref = -2` on `cat in {3,4,5,6}`, `span_ref = (lag << 1) | 1` on `cat == 7`) until a tool response succeeds (`~99.1%` of recovery sequences on `/data/train` reach a subsequent clean tool response).
  - Preserves `cats_mmap` strictly in `{0..8}` on disk (`0` extra memory bytes), emitting window-local categories `9: rec_args_synth`, `10: rec_args_copy`, `11: rec_think`, `12: fail_tool_dead` inside `recalibrate_window_cats` across both `/data/train` (`StageLoader`) and `/data/train/extra/` (`ExtraWindowStream` off-GIL + threaded workers), compatible with `CopySafe` prefix ramping (`base_cat` in lower nibble `0x0F`).
- **Step-Size-Invariant Loss & Calibration**:
  - `FusedDenseBF16CE` normalizes by `all_reduce_avg(w_tot.sum())`, so upweighting `cat 9/10` (`--rec_args_mult`, annealed smoothly toward `--rec_floor_mult` over late Stage-3 calibration) plus causal diagnosis context (`--rec_think_mult`, `--rec_fail_tool_mult`) preserves exact optimizer step scale while keeping `cat 9/10` `<tool_args>` 100% Bayes-calibrated (`conj_cat_lut[9:11] = False`).
- **Held-Out Recovery-Turn BPB Reporting**:
  - `_eval_static_val_bpb(..., return_rec=True)` decomposes held-out unseen-repo `<tool_args>` BPB into overall (`val_bpb`), recovery turns (`val_rec_bpb`), and regular turns (`val_reg_bpb`) in a single `all_reduce`.
