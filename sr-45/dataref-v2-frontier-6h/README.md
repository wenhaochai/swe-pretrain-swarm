# sr-45/dataref-v2-frontier (1h `3600s` & 6h `21600s` post-Job-19 v2 stack)

DATA-only synthesis on frozen `/opt/start/data_ref` v2 (`11/11` non-data `.py` files SHA-256 byte-identical).
Built directly on `Job 19` (`nanotb/595`: `0.193241` Dev AgenticBPB in `900.43s`, `-26.54 mbpb` vs `0.219778` control `nanotb/562`).

- **1h (`3600s`) tarball**: `/workspace/sr45-staged/dataref-v2-frontier/frontier_60m_v2.tar.gz`
  - `sha256`: `6db5fd0263d6e7960cce637ded19ffc3761fbe86e74d66cae21ba91315ae8d31`
  - `budget.json`: `{"seconds": 3600, "test_time_adaptation": false}` (`target_train_wall=3542.0s`, `post_reserve_s=20.0s`, `holdout_docs=48`, `gap_probe_docs=48`)
- **6h (`21600s`) tarball**: `/workspace/sr45-staged/dataref-v2-frontier/frontier_6h_v2.tar.gz`
  - `sha256`: `dacc2439306ee8812f10431d3f9af9bcee4aad63fc8e4a0e860738cb8e2f8765`
  - `budget.json`: `{"seconds": 21600, "test_time_adaptation": false}` (`target_train_wall=21528.0s`, `post_reserve_s=26.0s`, `holdout_docs=64`, `gap_probe_docs=64`)

## Verified Upgrades over `Job 19` (`nanotb/595`)
1. RECENT_FAILURES N0 pre-torch tempfile.tempdir + PYTHONDONTWRITEBYTECODE=1 + jit-excluded _pick_retok_dir (2.6x + 4 GiB headroom)
2. ctx_warmup=2730, warm_args_only=0, unified T//12 warm-prefix cap across compute_selection_plan, build_eval_aligned_bins, pack_fn, and extra_stream (sf_all >= T//12)
3. horizon_wide64=1 with accurate prim_share token horizon (wide75 tier_a_frac=0.75 active on 1h/6h, wide64 auto-gated on sub-epoch 15m) + one_win_per_sess=1
4. Deadlock-proof 8-rank AsyncCorpusPrep overlapping BPE fit (tok_fit_docs=4200) + retokenization + single-gather 9-category ToolArgsTokenTagger + session hashing behind _run_early_gpu_preflight (~15-20s cold-start savings)
5. 64KB L1 pres2 bigram bitmask prefilter in _retag_left_cropped_c7 (win_copy_fix=1, 100% cat 8 preserved) + 256-token block prefix-sum _ArgsSpanIndex (O(1) L2-resident has_args)
6. 4-probe SplitMix64 <tool_args>-positive window jitter at ep_i >= 1 + <eos>-aligned FA3 attention-area bin cost + StageLoader primary-only cursor & bounded epoch_cache (<=6)
7. Zero-offset judge-aligned offs_eval (strips trailing eos_id while preserving leading bos_id, max_wins=8) + fixed single <=45% rc==1 cap in pick_unseen_holdout_docs (48 docs on 1h, 64 docs on 6h) + 12-candidate spherical/linear SWA/EMA pool
8. Zero-drift wall-clock loop controller: target_train_wall=3542.0s / post_reserve_s=20.0s (1h, <=3600s) and target_train_wall=21528.0s / post_reserve_s=26.0s (6h, <=21600s)
