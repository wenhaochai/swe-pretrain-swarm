# data_ref_v2 — `sr-28/data-v2-exp09-poswin-repocomp-15m`

Built strictly on frozen `/opt/start/data_ref` v2 (`11/11` non-data `.py` files 100% SHA-256 byte-identical to `/opt/start/data_ref/`):

1. **Eval-Grid `<tool_args>`-Positive Uniform Windowing (`--pos_args_win=1`) + Exact Window-Causal Categories (`--win_local_cats=1`)**:
   - `eval_utils.py:_iter_doc_windows` evaluates `>T` documents on the exact `[0, S, 2*S, ..., L-T]` (`S = T // 2`) grid without `<tool_call>` start-boundary snapping.
   - `_ArgsSpanIndex` (`64`-token block prefix sum on `(cat==6)|(cat==7)`) and `_pick_extra_pos_args_offset` filter candidate windows on that exact `[0, S, 2*S, ..., L-T]` grid to `<tool_args>`-positive spans (`pos_cands`) and rotate uniformly across them on both primary `/data/train` and `/data/train/extra/`, paired with `span_ref.i32` exact window-causal `cat 7 -> 6` and `cat 8 -> 0/3` recalibration and `T // 12` (`--ctx_warmup=2730`) proportional warmup.
2. **Zero-Tokenizer-Drift Pre-Retok Repo-Complete Resolved Filter (`--res_filter_mode=2`)**:
   - Fits stock `ISO_HOMO_COPY_BPE_PAT` + `SystemBodyMacro` (`V=32,768`) on unfiltered `--data/train` first (`0` BPE drift), joins the overlapped Rank-0 metadata scan (`~0.0s` wait after preflight), and retains `100%` of `resolved == 1` sessions plus `1` clean trajectory (`min_fb <= L <= p90(L_r1)` closest to `median(L_r1)`) per `resolved == 0`-only repo, cutting CPU retokenization + pretagging + `/dev/shm` footprint by `~2.5x` while preserving repository breadth (`orig_repo_counts` passed to unseen-repo holdout selection; `use_res` active up to `p_res1 < 0.999`).
3. **Cache & Schedule Hygiene (`N0` + `--clock_post_warm=1`)**:
   - Explicit `0o755` per-rank `/tmp` Triton/Inductor/TorchExt cache dirs + `sys.dont_write_bytecode = True`, `K=8` Best-Fit `mp_shm` `ExtraWindowStream` with rank-synchronized SplitMix64 lockstep coin, `_PAD_STRIDE = 64`, and post-warmup `m_budget_s` recalibration so `t_frac` reaches `1.000` cleanly inside `budget.json`.
