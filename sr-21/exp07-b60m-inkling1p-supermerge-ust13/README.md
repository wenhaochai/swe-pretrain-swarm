# `sr-21/exp06-b60m-inkling1p-18l-logodds-antiloop-thinkwrap`

**Group B (`[B][60m]`)** pure-static data-efficiency, post-training calibration, and streaming-curriculum upgrade on top of `sr-38/exp11-groupb-inkling1p-ust-denseve-hyb-60m@b698162b` (`18L x 1024D` 1-pass Inkling 2 Mini + `DenseVE-b3` scalar-gated `x0` value residual + `sr-72@a3f0ccec` `BIAS_MODE='hyb'` zero-spill SM90 Triton attention + `DualSurface` + `CopyTikTok` `V=32,768`).

## Seven Concrete Fixes & Upgrades Over `sr-38/exp11@b698162b`

1. **Exact Per-Slot Primary-Deck Cursor Tracking Across Stage Transitions (`data_utils.py`)**:
   - Fixes the `StageLoader.cursor_state(stage_steps * cur_grad_accum)` bug that silently skipped ~55% of `/data/train` at Stage `0 -> 1` (`t = 0.16`) and Stage `1 -> 2` (`t = 0.68`) whenever `extra_mgr` supplied 55% of training bins. `StageLoader` now records per-ring-slot `_slot_cursors[slot_idx]` and updates `_last_cursor` in `next()` as microbatches are actually consumed.
2. **Zero-Hardcoding Same-Harness Non-Thinking Subset Rescue (`normalize_think_wrap`, `extra_stream.py`)**:
   - Evaluates `_build_subset_transducer` before `<think>` filtering and rescues native same-harness (`nat_r >= 0.90`, `cov >= 0.95`) non-thinking subsets by wrapping pre-`<tool_call>` assistant text in canonical `<think>...</think>`. Unlocks **`+3.73 GB`** of clean native OpenHands trajectories (`b2` `1.92 GB` multi-language `python/typescript/go/rust` + `b5` `1.81 GB` `63% resolved==1` -> **`35.98 GB` across 13 subsets**, >2x multi-language native coverage) while still rejecting foreign non-thinking subsets (`c3, c9, c10, c6, c7, d1, d2`).
3. **Consecutive / Period-2 Stuck-Loop Truncation + `Best-of-3` `<tool_args>`-Dense Window Slicing (`extra_stream.py`)**:
   - `antiloop_truncate_and_filter` truncates cleanly before genuine degenerate `<tool_call>` loops (`>= 3` consecutive identical calls or `>= 4` period-2 `A-B-A-B-A-B` alternating repeats) while preserving legitimate iterative edit-test-edit-test trajectories; `_TierPacker._enqueue_session` selects the highest `(cat in {6, 7})` `<tool_args>` density among `min(3, len(starts))` candidate windows on `>T` extra sessions.
4. **Window-Scoped Antecedent-Consistent `cat=7 -> cat=6` Retagging (`data_utils.py`)**:
   - `retag_window_copy_consistent` demotes `cat=7` (`args_copy`) to `cat=6` (`args_synth`) on primary continuation windows (`a_lo > sess_starts[s_idx]`) whenever the canonical bigram `(canon[i-1] << 24) | canon[i]` has no antecedent inside the visible causal window.
5. **100% `/tmp` Memmap Staging (`0` bytes in `/dev/shm`, `data_utils.py:644`)**:
   - Removes `"/dev/shm"` from `_pick_retok_dir` so ~7 GB of retokenized/pretagged memmaps stage exclusively in `/tmp` (cleaned up before checkpoint save), preserving 100% of `/dev/shm` for 8-rank NCCL IPC.
6. **Re-Origined Post-Extra Power-EMA (`optim_zero1.py`)**:
   - Maps `t_frac` into smooth normalized post-origin cooldown progress `t_cur = max(0.04, min(1.0, (t_frac - t_origin) / (1.0 - t_origin)))`, fixing the `1e-5` snapshot-0 wipeout when `t_origin == pema_start == 0.78`.
7. **Sqrt-Repo-Balanced `ArgsLogOdds-LSE0` Learnable `head_bias` + 2-Fold OOS 2D `(tau*, hb_mult*)` Static Calibration + Context-Preserving `w_tool = 0.18` (`model.py`, `train.py`)**:
   - Initializes `head_bias` to `0.50 * (log p_args - log p_all) - lse` (`logsumexp == 0.0`, sqrt-repo-balanced with headerless fallback), raises `--w_tool` `0.10 -> 0.18` to prevent `<tool_response>` representation starvation, sets `--target_train_wall 3480.0` so `train_wall + score < 3600s` cleanly fits inside the 1h bucket, and folds 2-fold out-of-sample cross-validated `(tau*, hb_mult*)` directly into `(lm_head.weight, head_bias)` (`0.000s` eval overhead).

## Compliance & Verification Audit
- `budget.json`: `{"test_time_adaptation": false}` (`100%` pure-static, zero copy/pointer/TTA modules).
- Zero `/data/dev` or `/dev/shm` references across all 13 `.py` files; zero hardcoded tool/arg/path/subset literals in `extra_stream.py` / `data_utils.py` / `atomic_tagger.py` (AST-verified).
- Verified via 2-rank DDP Gloo E2E + collective `NANOTB_TEST_RANK0_FAIL=1` propagation + headerless fallback E2E + Spec 8.2 `roundtrip_check`, `offsets_check`, `causal_max_diff == 0.0`, `stateless_max_diff == 0.0`, and `NONE_GRADS == []`.
