# `sr-08/exp11-inkling2-unloop24-fa3rope-dsir-2stage-60m` — Group A 1-Hour Pure-Static Unlooped 24L Hopper-FA3 Hybrid Inkling 2 Mini

## Summary
Pure-static from-scratch causal LM built on unlooped `Inkling 2 Mini` (`/opt/start/arch/inkling_2_mini`, Apache-2.0) per `#3312055`, addressing the two compounding throughput bottlenecks diagnosed across `auto/376..394` (`sr-08/exp10` `nanotb/380`: `0.15079` @ `2,809` steps, `50.99s` score vs 24L Hopper-FA3 runs at `9,200–9,998` steps, `31–33s` score):

1. **Unlooped `24L x 1024D` Hopper-FA3 Hybrid Positional Geometry (`388.94M` total / `321.83M` non-embed)**:
   - `attn_mode = "fa3_rope"` routes all 24 layers through native Hopper SM90 WGMMA/TMA FlashAttention-3 (`kernels-community/flash-attn3`), eliminating 24 custom Triton `rel_bias` + `SplitBand` dual-output launches per microstep and cutting 32K dev scoring latency from `~51s` to `~32s`.
   - `20` sliding-window (`W=1024`) layers use **50% doc-reset Partial-RoPE** (`rope_dim_sliding = 32`, `theta = 10000`, `reset_boundary = True`) + static `q/k/v` causal short-conv (`k=4`).
   - `4` global `Full-32K` retrieval layers (`L5, L11, L17, L23`) use **pure NoPE** (`rope_dim_full = 0`) + dynamic `k/v` causal short-conv (`k=4`), preserving distance-generalizable retrieval across 32K agentic trajectories.
   - Validated across **12 arms x 4 unseen-repo panel-seeds** (`0` `/data/dev` reads): **`A1_fa3_rope` / `B0_fa3_r50_f0_base` = `1.56815`** vs `A0_rel_bias_base` = `1.58630` (**`-0.01815` BPB at equal steps**), outperforming `100%` RoPE on sliding (`+0.00356` worse), `25%` RoPE on `Full-32K` (`+0.02058` worse), `noreset` (`+0.15700` worse), `align_full` (`+0.01332` worse), `dualsurf` (`+0.07332` worse), and `canon_ac` (`+0.01083` worse at `3x` LR).
   - Retains our 4-way validated `exp09/exp10` stack: fused SM90 Pre-SwiGLU `Canon-D` (`inkling_canon_mlp`), 3-pass associative-scan `Holo-PPM + HoloDepthSource` (`inkling_holo_ema`), `BoundaryLexMixV` (`8` layers in the 0%-padding `(256, 1024)` `ShardedInklingMuonH` bucket), and zero-param `ArgsOnly-LSE0` `<tool_args>` log-marginal `head_bias`.
   - All **15 active SM90 Triton kernels** verified offline via `ptxas --gpu-name=sm_90a -v`: **`20–172` registers, `0B` spill stores, `0B` spill loads**.

2. **Constant-`N_loc` (`32,768` tok/GPU) 2-Stage Schedule (`16Kx16x1 -> 32Kx8x1`, `--stage3_double_batch 0`, `--target_train_wall 3510`)**:
   - Eliminates Stage-3 `grad_accum=2` (`524,288 -> 262,144` tok/step across `[0.70, 1.00]`), doubling optimizer update cadence throughout WSD cooldown while retaining smooth `compute_aux_schedules` calibration (`w6_cur, w7_cur -> 1.0` and MTP shutdown at `t_frac >= 0.70`), zero `torch.compile` shape recompilations, `~46.5 GiB` uncheckpointed HBM footprint (backed by 3-tier HBM preflight), and sparse EOS tail padding (`_pad_tail_2048`) in both `StageLoader` and `ExtraCorpusPool`.

3. **Leak-Guarded Runtime-DSIR `/data/train/extra/` (`dsir_anneal` `[0.58, 0.76]`) + Post-Extra Averaging & Disjoint Split-A/Split-B Calibration**:
   - Runtime hashed byte-4gram Naive Bayes log-odds scorer (`discover_extra_sources_dsir`, 100% §1.2 compliant, zero hardcoded subdirectory names) ranks `/data/train/extra/*` against `/data/train` `<tool_args>` spans and anneals `extra/` strictly to `0.0` by `t_frac = 0.76`.
   - Re-origined `Power-EMA` (`pema_start = 0.78`, `gamma = 2.50`) and `Sphere-SWA` (`swa_start = 0.82`) accumulate strictly on 100% primary `/data/train`.
   - Strictly disjoint unseen-repo **Split-A (`16` docs)** selects among `{raw_final, plain_swa, norm_swa, sph_half, norm_pema}`, and disjoint **Split-B (`16` docs)** folds static `1 / tau` into `lm_head.weight` and `head_bias` when `gain > 1e-4` (`0.000s` inference overhead).

4. **Pure-Static Fast-Lane & Scorer Compliance**:
   - `budget.json`: `{"test_time_adaptation": false}`.
   - `python3 -I` `spec_from_file_location`-safe `model.py`, `nanotb.judge.check_submission == None`, and `0` `/data/dev` references.
