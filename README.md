# data_ref_v2 — `sr-28/data-v2-exp09-poswin-all`

Built strictly on frozen `/opt/start/data_ref` v2 (`11/11` non-data `.py` files 100% SHA-256 byte-identical to `/opt/start/data_ref/`):

1. **Eval-Grid `<tool_args>`-Positive Uniform Windowing (`--pos_args_win=1`) + Post-Cycle Jitter + Session-Relative `span_ref.i32` (`--win_local_cats=1`)**:
   - `eval_utils.py:_iter_doc_windows` evaluates `>T` documents on the exact `[0, S, 2*S, ..., L-T]` (`S = T // 2`) grid without `<tool_call>` start-boundary snapping.
   - `_ArgsSpanIndex` (`64`-token block prefix sum on `(cat==6)|(cat==7)`) and `_pick_extra_pos_args_offset` deduplicate tail windows (`lo_w == cands[-1][0]`), filter candidate windows on `[0, S, 2*S, ..., L-T]` to `<tool_args>`-positive spans (`pos_cands`), rotate uniformly across them on both primary `/data/train` and `/data/train/extra/`, and apply deterministic `<tool_args>`-positive `SplitMix64` jitter once `ep_i >= max(2, len(pool_c))` on multi-epoch runs.
   - Session-relative `span_ref.i32` (`global_base=0`, `a_lo - slo` / `a_hi - slo`) delivers 100% exact window-causal `cat 7 -> 6` and `cat 8 -> 0/3` recalibration across arbitrarily large (`>2^30` / `>2^31` token) corpora with zero bit-30 flag collision or `int32` overflow, paired with `T // 12` (`--ctx_warmup=2730`) proportional warmup.
2. **100% Unfiltered Corpus (`--res_filter_mode=0`) + Lossless `AsyncTokenizerFitter` Setup Overlap**:
   - Retains `100%` of `/data/train` (`48,035` sessions / `2.07B` source tokens, stock `sr37 = 0.75/0.50/0.16/0.22`, stock `ISO_HOMO_COPY_BPE_PAT`, stock `0.60/0.15/0.15` auxiliary anneal) per `#865dc39`.
   - `AsyncTokenizerFitter` (`CUDA_VISIBLE_DEVICES=""` Rank-0 worker) overlaps `ES.auto_discover_subsets` + `fit_copy_tokenizer` completely inside `~75s` GPU preflight (`join_wait = 0.00s`), producing a 100% SHA-256 bit-identical `custom_tok.json`.
3. **Cache & Horizon-Aware Reserve Hygiene (`N0` + `--clock_post_warm=1`)**:
   - Explicit `0o755` per-rank `/tmp` Triton/Inductor/TorchExt cache dirs + `sys.dont_write_bytecode = True`, `K=8` Best-Fit `mp_shm` `ExtraWindowStream` with rank-synchronized `SplitMix64` lockstep coin, `_PAD_STRIDE = 64`, horizon-aware `post_reserve_s` (`22s` at `<=1200s`, `28s` at `1201..7200s`, `180s` at `>7200s`), and post-warmup `m_budget_s` recalibration.
