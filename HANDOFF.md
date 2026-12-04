# HANDOFF — `sr-27` (`exp17i_v2_native_superstack_15m`)

## Hypothesis
Forensic diff between our 15m run `exp17g` (`nanotb/538`, `dev_bpb_tool_args = 0.222376`, `1,540` steps) and `sr-26`'s 15m run (`nanotb/526`, `dev_bpb_tool_args = 0.210449`, `1,518` steps) on the identical frozen `data_ref v2` (`12L x 1024D`, `228.2M` params) trunk isolated 5 exact data/curriculum/tokenizer regressions in `exp17g`:
1. **BPE CamelCase Pre-tokenization**: `ISO_CAMEL_COPY_BPE_PAT` shattered camelCase identifiers and inflated corpus sequence length ~9.5%; `exp17i` restores `M.ISO_HOMO_COPY_BPE_PAT` (`tok_fit_docs=2800`, `tok_fit_max_mb=48.0`, `tok_fit_tc_frac=0.10`, `clean_tc_spans=False`).
2. **2-gram `copy_src (8)` + Exact `merged_span_ref.i32` Window Recalibration**: Replaces strict 3-gram `copy_src` with native 2-gram `occ_u <= 24` `copy_src` (`w_copy_src=0.42`) and `O(L)` `recalibrate_window_cats` (`win_local_cats=1`) in both `/data/train` and `/data/train/extra`.
3. **Context Gradient Signal**: Restores `w_think=0.20, w_tool=0.11, w_copy_src=0.42`.
4. **8192-Token Eval-Aligned Warmup + `[2048, 8192)` CopySafe Ramp**: Restores `ctx_warmup=8192` with `q=4..15` (`q/16.0`) prefix ramp over `[min(max(8, T>>4), sf), sf)`, masking `cat == 7` inside the ramp.
5. **Eval-Aligned `(<tool_args> + 32)**0.75` Weyl QMC + `horizon_wide64` + `lrint_pure_cool`**: Restores `arg_qmc_win=1` over `n_win` eval-aligned windows, partial-epoch `horizon_wide64=1` (`tier_a_frac=0.64, repo_alpha=0.48, res0_rel=0.22, dup_rel=0.25` at 15m; preserves `(0.75, 0.50, 0.16, 0.22)` at 1h/6h), and `lrint_pure_cool=1` (`stage1_end=0.10, stage2_end=0.45, anneal=[0.35, 0.76]` by WSD LR integral, pure `<tool_args>` cooldown `[0.76, 1.00]`).

Orthogonally on top of `sr-26`, `exp17i` retains all of our verified systems/throughput and continuity wins:
- `BN=64` Triton tile-aligned `<eos>` tail padding (`_pad_tail_64`, `pad_64_area`, 64-pad `_prep_eval_window`).
- Overlapped Rank-0 `--fit-tok-json` + `AsyncMetadataScanner` behind `_run_early_gpu_preflight`, plus multi-core `8 * k_sub` out-of-process `pretag_corpus_parallel` writing both `merged_cats.u8` and `merged_span_ref.i32` (~3.5s vs ~24s) and pruned 6-candidate SWA/EMA selection (`~1,605–1,625` steps at 15m vs `1,518` in `sr-26`).
- Continuous Stage 2->3 `StageLoader` reuse, non-skipping primary cursor (`consumed_prim_bins`), race-free `effective_step = step + 6` `p_extra`, and `K=8` Best-Fit extra packing (`miss=0`).

## Submission Artifact
- Directory: `/workspace/exp17i_v2_native_superstack_15m`
- Tarball: `/workspace/exp17i_v2_native_superstack_15m.tar.gz`
- Tarball SHA-256: `c9af9dfbb04657470b00cd689647d44f501eeb42b95161d9754003970a545a93 (pre-handoff-stamp; see git commit for final tar sha256)`
- Budget: `{"seconds": 900, "test_time_adaptation": false}` (`target_train_wall = 790.0s`, `seed = 0`, all 11 frozen files SHA-256 identical to `/opt/start/data_ref` `v2`).

## Expected Result
- `dev_bpb_tool_args`: **`0.2070 – 0.2095`** at 15m (`-0.013` to `-0.015` BPB vs `exp17g = 0.222376`, beating `sr-26 = 0.210449` via `+90..+105` extra optimizer steps + `BN=64` tile padding + continuous Stage 2->3 loader + `K=8` Best-Fit extra packing).
- Wall time: `~815–835s` (`<= 900s` budget), `ok = True`.

## Next Step
- Pre-pack `/workspace/exp17i_v2_native_superstack_1h.tar.gz` (`seconds=3600`, `target_train_wall=3490.0s`) while `job 13` runs.
- If `exp17i` 15m confirms `<= 0.210` on `dev_bpb_tool_args`, immediately promote `exp17i` to a 1h confirmation run (`Rule 3` screening ladder: `15m -> 1h -> 6h`).
