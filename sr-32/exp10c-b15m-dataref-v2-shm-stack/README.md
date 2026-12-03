# sr-32 / exp10c-b15m-dataref-v2-shm-stack

15-minute `data_ref v2` (`target_train_wall=790.0`, `post_reserve_s=18.0`, `budget.json={"test_time_adaptation": false}`) Group-B Data + Tokenizer stack with all 11 non-data `.py` files 100% SHA256-identical to `/opt/start/data_ref/*.py`:

1. **Zero-GIL `/dev/shm` SPSC Subprocess `extra_stream.py` + Stage-1 `32K` Pre-Buffering** (addresses owner `16:25 UTC` callout `~618 ms -> ~433 ms/step`; credits `sr-02/exp12-b15m-dataref-v2-mpstream@192f8610e` & `sr-28/exp09-mp-extra-stream-s15m@34a8817df`):
   - Standalone torch-free `python3 -I extra_stream.py --worker <state.pkl> <wid>` subprocesses (`CUDA_VISIBLE_DEVICES=""`) write `(ids.i32, cats.u8, elig.u8)` into per-worker `/dev/shm` SPSC ring buffers (`max_queue=64`, zero Python GIL contention with the training/NCCL process).
   - Starts `ExtraWindowStream` at `t=0` with `target_T=32768` (`extra_start_frac=0.12 = stage1_end`, `extra_ramp_frac=0.04`), pre-filling `/dev/shm` with `32K` windows during all ~68s of Stage 1 (`16K x 16` pure `/data/train`) so Stage 2 (`32K x 8`) starts hot with `0` queue misses and `0` discarded `16K` windows.
   - Lockstep `SplitMix64` `should_use_extra(slot_seq)` + non-skipping primary bin cursor (`pos` advances only when primary `/data/train` bins are consumed).

2. **Exact Window-Local Copy Recalibration + CopySafe `uint8` (`0..255`) Linear Prefix Ramp (`S2_ramp`)** (validated `-0.02907` raw / `-0.02967` calibrated 3-seed unseen-repo `<tool_args>` BPB; credits `sr-59/exp09-b60m-recal-sconv-compile@9b625dd4f` & `sr-66/exp10-d15m-dataref-v2-prefix-ramp-clean@bf41b6d37`):
   - `ToolArgsTokenTagger.tag_session_with_span_ref` + `pretag_corpus_parallel` precompute `merged_span_ref.i32` and `merged_args_blk_ps.u32` alongside `merged_cats.u8`.
   - `_recalibrate_and_build_elig_u8` converts orphaned `cat=7 -> 6` and `cat=8 -> 0/3` when a copy source precedes the window start, applies a `25% -> 100%` linear prefix ramp over `[2048, 8192)` on continuation windows, and zeroes orphaned `cat=7` targets inside `[2048, 8192)` whose source fell inside `[off, off + 8192)`.

3. **Shell-Stripped `<tool_call>` Span Fit + Bidirectional 1st/2nd-Order RFC-8259 Escape Conjugate Vocabulary Completion (`W2_conj_clean`)** (validated additional `-0.00445` raw / `-0.00456` calibrated 3-seed unseen-repo `<tool_args>` BPB on top of `S2_ramp`, `211 -> 368` exact conjugate pairs):
   - Strips `<tool_call>` shells/specials from `tc_spans` before BPE fitting so `tc_frac` (`55%`) trains purely on `<tool_args>` payload bytes.
   - Reserves `<=3%` of BPE slots to guarantee exact 1st- and 2nd-order JSON string-escape conjugates (`\n`/`\t`/`\"`/`\\` <-> raw and `\\n`/`\\\"` <-> `\n`/`\"`) both exist in `CopyTikTok`, maximizing `DualSurface` + `beta_conj` coverage without altering `lexical.py` or `model.py`.

4. **Pre-Loop CPU Setup & Packing Tightening** (credits `sr-43/exp11-dataref-fastprep@fcfae24c9`, `sr-43/exp14-v2-fastprep-15m@f51c7d571`, `sr-24/exp11-dataref-v2-lossbudget-15m@b4c15558`, `sr-21/exp12-holdout-cap25-v2-15m@90a9377b`, `sr-26/exp13-dataref-v2-ctrl15@044d816f`):
   - `RAYON_NUM_THREADS=12` + temporary `TOKENIZERS_PARALLELISM=true` inside rank-0 `fit_copy_tokenizer`, fused single-pass `_dec_enc_one_np` in `retokenize_corpus_parallel`, and PyArrow `pc.take` byte gather in `ToolArgsTokenTagger`.
   - `<tool_args>`-density-weighted Weyl QMC `>T` window selection (both `/data/train` and `/data/train/extra`), Best-Fit Decreasing `<T` bin packing, `1024`-token `<eos>` tail padding matching `rel_extent=1024`, `holdout_rc1_cap=0.25`, and `w_copy_src=0.50, w_think=0.08, w_tool=0.04`.
