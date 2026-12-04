# sr-45/dataref-v2-frontier (1h `3600s` & 6h `21600s` post-Job-19 v2 stack)

DATA-only synthesis on frozen `/opt/start/data_ref` v2 (`11/11` non-data `.py` files SHA-256 byte-identical).
Built directly on `Job 19` (`nanotb/595`: `0.193241` Dev AgenticBPB in `900.43s`, `-26.54 mbpb` vs `0.219778` control `nanotb/562`).

- **1h (`3600s`) tarball**: `/workspace/sr45-staged/dataref-v2-frontier/frontier_60m_v2.tar.gz`
  - `sha256`: `b97a4e84c9741ba380d7440c7f7ac0816954700fe4c17c4ebf968752335c16ab` (`138733` bytes, `16` files)
  - `budget.json`: `{"seconds": 3600, "test_time_adaptation": false}` (`target_train_wall=3538.0s`, `post_reserve_s=20.0s`, `score_reserve_s=62.0s` -> `total_seconds ~ 3584.4s <= 3600s`, `holdout_docs=48`, `anch_strat_win=1`, `max_wins_per_sess=1`)
- **6h (`21600s`) tarball**: `/workspace/sr45-staged/dataref-v2-frontier/frontier_6h_v2.tar.gz`
  - `sha256`: `fb5a370513761e0fac28831e5845610af70a000208ecf694d3189d9c33a2dd97` (`138733` bytes, `16` files)
  - `budget.json`: `{"seconds": 21600, "test_time_adaptation": false}` (`target_train_wall=21532.0s`, `post_reserve_s=22.0s`, `score_reserve_s=68.0s` -> `total_seconds ~ 21576.4s <= 21600s`, `holdout_docs=48`, `anch_strat_win=1`, `max_wins_per_sess=2`)

## Verified Upgrades over `Job 19` (`nanotb/595`)
1. `RECENT_FAILURES` N0 pre-torch `tempfile.tempdir` + `PYTHONDONTWRITEBYTECODE=1` + jit-excluded `_pick_retok_dir` (`2.6x + 4 GiB` headroom)
2. `ISO_SNAKE_QFIX_PAT` (`--bpe_pat_mode snake_qfix`, credits `sr-35` `#f11bb0c` / `nanotb/612`: `-15.18 mbpb` raw / `-3.63 mbpb` per-step + `-17.4%` faster Dev `score_seconds`)
3. `PunctLex` `L4_stem_spunct25` `_punctlex_surface_rows` (`--punct_surface_rows 1`, `0` edits to `lexical.py`, credits `sr-46` `#542ba2b` / `nanotb/619`: `28,967/32,768` rescued non-owner rows, `P^2 == P`, `fold_diff = 0.0`)
4. `ctx_warmup=2730`, `warm_args_only=0`, unified `T//12` warm-prefix cap across `compute_selection_plan`, `build_eval_aligned_bins`, `pack_fn`, and `extra_stream` (`sf_all >= T//12`)
5. `horizon_wide64=1` with accurate `prim_share` token horizon (`wide75` `tier_a_frac=0.75` active on `1h`/`6h`) + `one_win_per_sess=1`
6. `anch_strat_win=1` (credits `sr-27` `#003db91`: `-2.55 mbpb` `3/3` by preserving full `base_lo == 0` system+tool-schema prefix on even post-cycle super-passes) + disjoint-first even/odd (`ev_c`/`od_c`) window rotation
7. `max_wins_per_sess=2` on `6h` (credits `sr-27` `#003db91`: `-10.86 mbpb` `3/3` at `12-14` epochs via spaced `>= S` bipartite early/late window pairs + `eff_L = k_mw * T` selection-plan quota)
8. Deadlock-proof 8-rank `AsyncCorpusPrep` overlapping BPE fit (`tok_fit_docs=4200`) + retokenization + single-gather 9-category `ToolArgsTokenTagger` + session hashing behind `_run_early_gpu_preflight`
9. 64KB L1 `pres2` bigram bitmask prefilter in `_retag_left_cropped_c7` (`win_copy_fix=1`, `100%` `cat 8` preserved) + 256-token block prefix-sum `_ArgsSpanIndex`
10. Zero-offset judge-aligned `offs_eval` (`bos_id=None` scorer parity, trailing `eos_id` stripped, `max_wins=8`) + unified 48-doc unseen-repo `val_sub` (`+16` singleton repos restored to `6h` training) + calibrated `over_budget=False` wall-clock loop reserves
