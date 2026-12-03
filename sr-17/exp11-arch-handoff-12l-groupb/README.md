# sr-17/exp11-b60m-inkling1p-groupb-synergy

**Group B (`sr-17`) — 60-Minute Speedrun (`<= 3,600 s`) on 1-Pass Fast `12L x 1024D` Unlooped `Inkling 2 Mini` + Group B Unseen-Repo Synergy:**

1. **Fast Hopper Kernel Stack & `12L x 1024D (5:1 SWA:Full, block=3)` Trunk (`loop_num_passes = 1`)**:
   - Unlooped `12L x 1024D x 3072` `Inkling 2 Mini` (`sliding_window_pattern = 6, full_attn_offset = 1` -> `L5, L11` Full-32K Orthonormal DCT-II Split-Band FlashAttention-3 + `10` Sliding-1024 layers, `n_layers_per_attn_res_block = 3`, `SmearGate`, `SublayerScale(2.0, 0.5)`, `indep_head = 1`, compile-away 4-channel `DualSurface`, `vocab = 16,384` `IsoHomoCopyTikTok` with runtime `SystemBodyMacro`).
   - **Fused Triton `inkling_attnres_v2` (`BlockAttnRes + RMSNorm`)** + **Single-GEMM `[N, 2*I]` `canond_swiglu_packed` (`Canon-D`)** + **`<eos>`-Isolated `BoundaryMSAR12`** (`-10.28 mBPB`, `3/3` unseen-repo seeds in Wave-6b).
   - All-12-layer **`NorMuonH DenseVE`** (`use_dense_ve = 1`): single fused `[N, 1024] @ [1024, 3072]` BF16 GEMM projecting token surface embeddings `x0` into 12 gated `256`-D per-layer value residuals.
   - 3-stage `8Kx32 -> 16Kx16 -> 32Kx8` (`stage_fracs = 0.22,0.48,0.30`, `0` activation checkpointing, `~9,700` steps / `~2.54B` tokens in `3,510 s`) + `FusedDenseBF16CE` with zero-extra-SMEM **Symmetric Logit Softcap (`30 * tanh(z / 30)`)** (`32 KiB` SMEM / 396 CTAs preserved).
   - **Frobenius-Sphere `ShardedInklingMuonH` 1-Hour WSD Calibration**: `peak_muon_lr = 0.0130, peak_adam_lr = 0.0052` at `D = 1024`, `lr_cool_start = 0.22` (`wsd_decay = 0.78`), `lr_min_ratio = 0.015`, `bg_anneal_end = 0.76` + Cause-N3 contiguous `@register_fake` + Cause-N4 per-rank `/tmp/nanotb_jit_{uid}_{pid}_r{rank}` isolation.

2. **Group B Zero-Hardcoding (`README.md §1.2`) Primary + `/data/train/extra/` `<tool_args>` Yield & 3-Phase Curriculum**:
   - **`PropExact(0.05)` `<tool_args>`-Proportional Low-Discrepancy Window Selection** across both primary (`data_utils.py`) and extra (`extra_stream.py`) trajectories, concentrating gradient compute onto genuine `<tool_args>` spans without tail starvation.
   - **Runtime Anti-Loop Truncation (`k = 3`, runtime `p99` primary assistant-turn cap) + `extra_prompt_cap = 2` + Zero-Args Window Drop** (`extra_stream.py`, zero hardcoded split/tool/repo/language/path constants), truncating repetitive looping extra suffixes (`2.87x` `<tool_args>` window yield).
   - **3-Phase Primary-Anchored Extra Schedule**: `100%` Primary Warmup `[0.00, 0.22)` -> `34%` Cleaned Extra Injection `[0.22, 0.58)` -> Smooth Linear Anneal `[0.58, 0.76)` -> `100%` Primary `res=1` (`cool_res0_rel = 0.02`) Cooldown `[0.76, 1.00]`.

3. **Group B Repo-Balanced Readout Prior, Post-Extra `Blend50` Weight Averaging Tournament, & `rcap = 6.0` 2-Stage OOF Bayesian Calibration**:
   - **`1 / sqrt(repo_doc_count)` Inverse-Sqrt Repo-Balanced `ArgsLogOdds-LSE0` (`s = 0.45`) & `PMI` (`sm = 5.0`) Readout Priors** (`logsumexp(b_0) == 0`), preventing high-multiplicity training repos from biasing novel-repo readout priors.
   - 8-rank sharded unseen-repo holdout tournament (`M.uncompiled_blocks()` eager eval guard) across 11 strictly post-extra (`[0.78..1.00]`) candidates (`live`, `pema*`, `swa_*`, sphere-reprojected `blend50_tight`, `blend50_mid`, `blend45_pema2`, `bema_mid_025`) + split-half 2-fold guarded post-softcap Stage-1 2D `(1/tau*, delta_pmi*)` + Stage-2 `rcap = 6.0` doc-repeat-capped Empirical-Bayes `post_id_inv_tau[ids[t]]` (`budget.json`: `{"test_time_adaptation": false}`, strictly causal & stateless).
