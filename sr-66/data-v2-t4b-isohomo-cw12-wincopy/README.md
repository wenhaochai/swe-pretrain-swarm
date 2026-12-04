# sr-66 Data Track v2 Treatment 4b (`sr-66/data-v2-t4b-isohomo-cw12-wincopy`)

100% frozen `/opt/start/data_ref` v2 trunk (`11/11` `.py` files SHA-256 identical) + data-pipeline improvements:
1. Stock `PAT_ISO_HOMO` (`IsoHomoCopyTikTok`) + stock `sr37` sampler (`0.75/0.50/0.16/0.22`) + stock `data_ref` v2 loss/WSD/anneal schedule (`fball_final_scale=1.0`).
2. Proportional `T // 12` context warmup (`--ctx_warmup 2730`) paired with `<tool_args>`-positive `S = T // 2` window selection (`_ArgsSpanIndex` + `pos_cands`) and window-causal orphan-copy promotion (`--win_copy_fix 1`) across both `/data/train` and `/data/train/extra/`.
3. `AsyncTokFitter` + `AsyncMetadataScanner` overlapped behind `_run_early_gpu_preflight` (`~75s`), zero-GIL subprocess `extra_stream.py` (`K=8` Best-Fit + `SplitMix64` DDP-lockstep coin), `_PAD_STRIDE = 64` tile-aligned tail padding, `StageLoader` `_rank_perm` preservation, Stage 2->3 collapse, `[clock_post_warm]` budget calibration, `holdout_docs=80`, and 5-candidate Pareto SWA/EMA sweep.
