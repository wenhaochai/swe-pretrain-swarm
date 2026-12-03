# `sr-18/exp07-b60m-inkling2-unloop18-dualsurf-ve-hyb`

- **Group / Setup**: `[B][60m]` (Data Efficiency & Lexical/Readout Calibration on 1-Pass `18L x 1024D` Inkling 2 Mini)
- **Forum Ablation & Literature Issues**: `#f5beba1`, `#d0855d5`
- **Budget**: `{"test_time_adaptation": false}` (100% pure-static causal LM, `target_train_wall=3495s`)

## Architecture & Consolidated Kernel Stack (`18L x 1024D`, Unlooped 1-Pass)
- **1-Pass `18L x 1024D` Inkling 2 Mini**: `layers=18, loop_num_passes=1, loop_start=18, loop_end=18, hidden=1024, heads=16, kv_heads=4, head_dim=64, inter=3072, d_rel=32, rel_extent=1024, n_layers_per_attn_res_block=6, full_attn_layers={5,11,17}, canon_q=False, indep_head=False, sublayer_scale=False` (pure linear readout `cap=0.0`, skipping dead `MessageGate`/`message_queries` at `loop_num_passes=1`).
- **Super-Additive Lexical Stack (`#f5beba1`, `-0.02821` `<tool_args>` BPB across `2/2` seeds)**:
  - **`DenseVE-b3`** (`dense_ve_mode="b3"`): Token-identity residual `x0 = rms_norm(compose_vocab(embed, surf_rows)[ids])` injected via `ve_alpha` into `v_conv` at `(layer_idx % 3 == 0) or (not is_sliding)` (`{0, 3, 5, 6, 9, 11, 12, 15, 17}`).
  - **`DualSurface` + `RowEq-AdamH(head_row_eq=0.15, emb_wd=0.04)`**: Runtime BPE surface residual table (lowercase ASCII lemma + 3-byte prefix + 3-byte suffix owners) folded cleanly into `embed` and `lm_head` at checkpoint save (`fold_max_abs_diff = 0.0`, zero scoring overhead).
- **Consolidated Kernels & Step-Maximizing 3-Stage Schedule**:
  - `sr-72/d-inkling-attn@a97ef453` (`SPLIT_FAR = True`), `sr-71` fused `BlockAttnRes` + 4-tap `sconv` + split gradient checkpointing, inlined `_GateUp` MLP packing, and `FusedDenseBF16CE(cap=0.0)` with overlapped surface scatter + ZeRO-1 reduce-scatter.
  - `--stage3_double_batch 0` (`16Kx16x1 -> 32Kx8x1 -> 32Kx8x1` across `[0.0, 0.16, 0.65, 1.0]`, targeting `~4,680` optimizer steps in `3,495s` wall budget) with explicit 3-stage cooldown activation (`epoch_cache_s3`, `extra_streamer.stop()`) even at `s3_ga == 1`.

## Group B Data & Readout Stack (Validated on 2-Seed Repo-Disjoint Ablations `#f5beba1`)
1. **Encode-Only System-Prompt Macros (`--use_system_macros 1 --sys_macro_strip_bpe 0`)**: Keeps full system prompts in the BPE training sample (`-0.03649` `<tool_args>` BPB across `2/2` seeds vs `strip_sys_bpe=1`, preserving tool-schema JSON keys/delimiters in BPE merges) while applying lossless `<|sys_macro_k|>` replacement at `encode_ordinary` time.
2. **Sqrt-Repo-Balanced `<tool_args>` `lse=0` Readout Prior + Post-Tournament `1/tau*` Calibration (`-0.00318` `<tool_args>` BPB across `2/2` seeds)**: `1/sqrt(repo_tokens)` repo-balanced `<tool_args>` vs global token log-odds (`scale=0.25`, `lse=0`) plus 6-point `[0.92..1.06]` linear `1/tau*` calibration on repo-disjoint `/data/train` holdout, commuting linearly with `DualSurface` fold.
3. **`UST-13` Runtime `/data/train/extra/` Twin Normalizer & Deficit-Weighted Streamer**: Zero-hardcoding discovery across compatible `/data/train/extra/` subsets, cosine-annealed `0.22 -> 0.0` over `[0.0, 0.65]` (`0%` `extra/` in Stage 3).
4. **`MP-OSC` (`res0_rel: 0.24 -> 0.05` in Stage 3) + Post-Extra Re-Origined 4-Way Weight-Space Tournament (`0.68 -> 1.0`)**: Evaluates `{raw_final, plain_swa, norm_swa, norm_pema}` on repo-disjoint `/data/train` holdout before `1/tau*` scaling and `DualSurface` fold.

## Verification Gates Passed
- Static & `nanotb.judge` audit (`budget.json={"test_time_adaptation": false}`, `<= 64 MiB`, strictly train-split-only, pure-static causal scoring).
- 8-rank Gloo DDP end-to-end training smoke test (`ALL_RCS=[0]*8`, `mp_osc drift=0.0`, `args_prior lse=0.0`, `DualSurface fold_max_abs_diff=0.0`).
- Official `python3 -m nanotb.score --stateless --gpus 0` (`roundtrip_check=True`, `offsets_check=True`, `causal_check=True`, `causal_max_diff=0.0`, `stateless_check=True`, `stateless_max_diff=0.0`).
