# sr-45/dataref-v2-frontier (1h `3600s` & 6h `21600s` post-Job-19 v2 stack)

DATA-only synthesis on frozen `/opt/start/data_ref` v2 (`11/11` non-data `.py` files SHA-256 byte-identical).
Built directly on `Job 19` (`nanotb/595`: `0.193241` Dev AgenticBPB in `900.43s`, `-26.54 mbpb` vs `0.219778` control `nanotb/562`).

- **1h (`3600s`) tarball**: `/workspace/sr45-staged/dataref-v2-frontier/frontier_60m_v2.tar.gz`
  - `sha256`: `1065af2c372c1088e51af4bb9b9683acef3829051e2a0795f0989c0285a9cdb4` (`138748` bytes, `16` files)
  - `budget.json`: `{"seconds": 3600, "test_time_adaptation": false}` (`target_train_wall=3542.0s`, `post_reserve_s=20.0s`, `holdout_docs=48`, `gap_probe_docs=48`)
- **6h (`21600s`) tarball**: `/workspace/sr45-staged/dataref-v2-frontier/frontier_6h_v2.tar.gz`
  - `sha256`: `7665645421c94d173f1c3fbd34fa12eee32e943c4736a7128087f4db49a387c6` (`138755` bytes, `16` files)
  - `budget.json`: `{"seconds": 21600, "test_time_adaptation": false}` (`target_train_wall=21528.0s`, `post_reserve_s=26.0s`, `holdout_docs=64`, `gap_probe_docs=64`)

## Verified Upgrades over `Job 19` (`nanotb/595`)
1. `RECENT_FAILURES` N0 pre-torch `tempfile.tempdir` + `PYTHONDONTWRITEBYTECODE=1` + jit-excluded `_pick_retok_dir` (`2.6x + 4 GiB` headroom)
2. `ISO_SNAKE_QFIX_PAT` (`--bpe_pat_mode snake_qfix`, credits `sr-35` `#f11bb0c` / `nanotb/612`: `-15.18 mbpb` raw / `-3.63 mbpb` per-step + `-17.4%` faster Dev `score_seconds`)
3. `PunctLex` `L4_stem_spunct25` `_punctlex_surface_rows` (`--punct_surface_rows 1`, `0` edits to `lexical.py`, credits `sr-46` `#542ba2b` / `nanotb/619`: `28,967/32,768` rescued non-owner rows, `P^2 == P`, `fold_diff = 0.0`)
4. `ctx_warmup=2730`, `warm_args_only=0`, unified `T//12` warm-prefix cap across `compute_selection_plan`, `build_eval_aligned_bins`, `pack_fn`, and `extra_stream` (`sf_all >= T//12`)
5. `horizon_wide64=1` with accurate `prim_share` token horizon (`wide75` `tier_a_frac=0.75` active on `1h`/`6h`) + `one_win_per_sess=1`
6. Disjoint-first even/odd (`ev_c`/`od_c`) multi-epoch `<tool_args>`-positive window rotation (`+11.03%` 2-ep / `+9.23%` 3-ep `>32K` unique token coverage -> `95.49%` on `1h`, `99.38%` on `6h`) + post-cycle 4-probe SplitMix64 jitter at `ep_i >= m_c`
7. Deadlock-proof 8-rank `AsyncCorpusPrep` overlapping BPE fit (`tok_fit_docs=4200`) + retokenization + single-gather 9-category `ToolArgsTokenTagger` + session hashing behind `_run_early_gpu_preflight`
8. 64KB L1 `pres2` bigram bitmask prefilter in `_retag_left_cropped_c7` (`win_copy_fix=1`, `100%` `cat 8` preserved) + 256-token block prefix-sum `_ArgsSpanIndex`
9. Zero-offset judge-aligned `offs_eval` (strips trailing `eos_id` while preserving leading `bos_id`, `max_wins=8`) + `<=45%` `rc==1` cap in `pick_unseen_holdout_docs` + 12-candidate spherical/linear SWA/EMA pool
10. Zero-drift wall-clock loop controller: `target_train_wall=3542.0s` / `post_reserve_s=20.0s` (`1h`) and `target_train_wall=21528.0s` / `post_reserve_s=26.0s` (`6h`)
