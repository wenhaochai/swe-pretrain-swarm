# sr-42 data_v2_exp05 (Group B — Data efficiency on frozen `/opt/start/data_ref/` v2)

All 11 frozen architecture/kernel/optimizer/eval `.py` files (`model.py`, `lexical.py`, `optim_zero1.py`,
`cuda_kernels.py`, `eval_utils.py`, `inkling_attn_fused.py`, `inkling_attnres_v2.py`, `inkling_ckpt.py`,
`inkling_sconv.py`, `inkling_static_sconv.py`, `source_bytes.py`) are 100% SHA-256 byte-identical to
`/opt/start/data_ref/` v2. Only `train.py` and `extra_stream.py` are modified:

1. **6-body `SystemBodyMacro` (`sys_counts.most_common(12)`)**: Captures recurring `extra/` system prompt
   bodies (compressing `30.9 KB` static system prompts to `1` macro token) while keeping dynamic tool-schema
   system prompts literal (`roundtrip_check` and `offsets_check` exact).
2. **`nanotb/bpb.py`-isomorphic `shifted_bos=1` + `scorer_exact_cal=1` + window-local `cat 7 -> 6` causal repair**:
   Places `bos_id` at index `0` of shifted (`off > 0`) windows in both `train.py` and `extra_stream.py` before
   retagging left-cropped `<tool_args>` tokens whose `<|begin_of_text|>..<tool_args>` prefix inside the window
   lacks their canonical identifier (`cat 7 -> 6`), and runs SWA selection + `1/T*` calibration on exact
   `L_win = T_w - 1` `eos`-stripped `bos`-prepended windows matching `nanotb/bpb.py`.
3. **Zero-GIL `/dev/shm` `extra_stream` + `AsyncTokenizerFitter` + `horizon_wide64=0` (`0.75/0.50/0.16/0.22`)**:
   Overlaps CPU `auto_discover_subsets` + `fit_copy_tokenizer` (`CUDA_VISIBLE_DEVICES=""`, isolated `LOCAL_RANK="tokfit"`
   `/tmp` cache) with Rank-0 GPU Triton preflight (`~26s` saved, bit-identical `custom_tok.json`), keeps crisp
   `tier_a_frac=0.75, repo_alpha=0.50, res0_rel=0.16, dup_rel=0.22` across `15m`/`1h`/`6h` (with `clock.budget_seconds()`
   auto-horizon sizing and post-cycle `<tool_args>` SplitMix64 window jitter), `K=8` Best-Fit packing (`_PAD_STRIDE=64`),
   `copy_weight=2730`, Stage `2->3` collapse, 5-cand Pareto SWA, and `eval_curve`-gated `train_probe_docs` (`post_reserve_s=28.0`).
