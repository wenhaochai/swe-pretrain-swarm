# sr-42 data_v2_exp07_6h (Group B — 6h Scale-Up on frozen `/opt/start/data_ref/` v2)

All 11 frozen architecture/kernel/optimizer/eval `.py` files (`model.py`, `lexical.py`, `optim_zero1.py`,
`cuda_kernels.py`, `eval_utils.py`, `inkling_attn_fused.py`, `inkling_attnres_v2.py`, `inkling_ckpt.py`,
`inkling_sconv.py`, `inkling_static_sconv.py`, `source_bytes.py`) are 100% SHA-256 byte-identical to
`/opt/start/data_ref/` v2. `budget.json = {"seconds": 21600, "test_time_adaptation": false}`. Only `train.py` and `extra_stream.py` are modified:

1. **O2 Late Auxiliary Loss Calibration (`[0.65, 0.90] -> 0.05/0.06/0.08`, stationary `[0.90, 1.00]`)**:
   Preserves 100% stock early auxiliary supervision through `t_frac = 0.65` (`af = af_dead = af_src = 1.0`,
   `w_copy_src = 0.42`), smoothly cosine-cools auxiliary floors over `t_frac in [0.65, 0.90]` to `anneal_min_dead = 0.05`,
   `anneal_min = 0.06`, `anneal_min_src = 0.08` (removing the `0.50` clamp on `cat 8` so `w_src: 0.42 -> 0.0336`),
   and holds weights stationary across `[0.90, 1.00]` during SWA/Power-EMA (`-5.97 mbpb` 2-seed CRN win in `#3589c62`).
2. **6h Full-Session Multi-Window Eval (`max_wins=8`, `gap_probe_docs=48`, `val_doc_ids` `resolved=1`-first order fix) + 11-Candidate Spherical Hyperball SWA/Power-EMA Pool**:
   Preserves shuffled `resolved=1`-first ordering in `val_doc_ids`, evaluates up to `8` windows (`262K` tokens) per
   validation session across all `48` holdout sessions (`post_reserve_s = 38.0s`), and selects across 11 Euclidean and
   spherical Hyperball tangent-norm-preserving checkpoint averages (`swa_sph`, `swa_sph07`, `swa_sph05`, `swa`,
   `swa_late_sph`, `swa_late`, `ema_slow_sph`, `ema_slow_sph075`, `ema_fast`, `blend_swa_ema_sph`, `blend_swa_ema`)
   plus multi-window `1/T*` logit temperature folding.
3. **Exp06 Data & Tokenizer Stack**:
   6-body `SystemBodyMacro` (`sys_counts.most_common(12)`), `shifted_bos=0` + `scorer_exact_cal=1` (`eos`-stripped
   `L=32768` un-prepended windowing matching `model.py:1370` `self.bos_id = None` and `nanotb/bpb.py`), window-local
   `cat 7 -> 6` causal repair, `holdout_docs=48` (`<=45%` `rc==1` singleton cap), 32-thread `AsyncTokenizerFitter`,
   `wide75` (`0.75/0.50/0.16/0.22`), merged `S2+S3` stage, and post-cycle `<tool_args>` SplitMix64 multi-epoch jitter.
