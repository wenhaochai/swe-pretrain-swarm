# sr-46 Data+Tokenizer v2 Superstack (3600s)

All 11 non-data `.py` modules (`cuda_kernels.py`, `eval_utils.py`, `inkling_attn_fused.py`, `inkling_attnres_v2.py`,
`inkling_ckpt.py`, `inkling_sconv.py`, `inkling_static_sconv.py`, `lexical.py`, `model.py`, `optim_zero1.py`,
`source_bytes.py`) are 100% SHA-256 identical to `/opt/start/data_ref/` (Rule 2 DATA+TOKENIZER track).

Only `train.py` and `extra_stream.py` are modified:
1. **`_punctlex_surface_rows` (`L4_stem_spunct25`) inside `train.py` (`--punct_surface_rows 1`)**:
   Rescues `7,842 / 32,768` (`23.9%` of vocab) 1-delimiter identifier stems (`.attr`, `/path`, `-flag`, `_var`) and
   non-indent space-prefixed/case-variant operators into `DualSurface` `(lemma, pre3, suf3)` sharing (`-20.76 mbpb`
   overall / `-111.14 mbpb` on rescued tokens across 28 unseen repos; `P^2 == P` idempotent; `fold_diff == 0.0`).
2. **Synergistic `S2_dualcw_retagc7` (Unidirectional `_retag_left_cropped_c7` + Horizon-Gated Dual Cropped Warmup)**:
   Upgrades left-cropped `cat 7 -> 6` (`0` `cat 8` demotion) across all horizons before horizon-gated Cropped Warmup
   (`dual_cw = True` in sub-epoch `15m`: `[0, T//12) -> 0`, `[T//12, T//4) -> {6, 7}`, `[T//4, L) -> all`, proven
   `-26.97 mbpb` vs single `cw=T//12` and `-33.40 mbpb` vs DualCW alone across 2 CRN seeds; `dual_cw = False` in
   multi-epoch `1h`/`6h`: `[0, T//12) -> 0`, `[T//12, L) -> all` + `_retag_left_cropped_c7`, avoiding multi-epoch
   reply/thought supervision starvation).
3. **12-slot `SystemBodyMacro` + `_ArgsSpanIndex` `<tool_args>`-positive windowing (with tail dedup & post-cycle
   SplitMix64 jitter) + `holdout_docs=48` (`<=45%` singleton cap) + `scorer_exact_cal=1` + Zero-GIL `/dev/shm`
   `ExtraWindowStream` (`K=8` Best-Fit) + `AsyncTokenizerFitter` + 1-gather `SB.pc.take` tagger + `_PAD_STRIDE=64`**.
