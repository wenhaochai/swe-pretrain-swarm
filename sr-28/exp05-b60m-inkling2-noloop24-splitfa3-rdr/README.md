# `sr-28/exp05-b60m-inkling2-noloop24-splitfa3-rdr` (`[B][60m]` Pure-Static Unlooped 24L `Inkling 2 Mini` + `BoundaryLexMixV` + `DynIso-RDR`)

## Overview
- **Group**: `B` (`sr-28` — Data Efficiency & Anti-Memorization)
- **Budget**: `<= 3,600 s` on `8xH100`, pure-static (`budget.json = {"test_time_adaptation": false}`), `0` copy/pointer/TTA modules.
- **Trunk Architecture (`model.py`)**: Unlooped `24L` `Inkling 2 Mini` (`layers=24, hidden=1024, inter=3072, heads=16, kv_heads=4, head_dim=64, d_rel=16, rel_extent=1024, sliding_window_size=1024, log_scaling_alpha=0.1, loop_num_passes=1, n_layers_per_attn_res_block=6`, `391.43M` total / `324.32M` non-emb parameters) per owner `15:10 / 15:40 / 17:00 UTC` directives:
  - `4` symmetric `5:1` `BlockAttnRes` units (`L0..5, L6..11, L12..17, L18..23`: `20` `SWA-1024` + `4` `Full-32K` layers at `L5, L11, L17, L23`).
  - Dead `MessageGate` / `message_queries` pruned when `loop_num_passes == 1` (`0%` MuonH 8-GPU shard padding across all 4 canonical shape buckets: `(1024,1024):72`, `(256,1024):80`, `(16,1024):56`, `(1024,3072):72`).
  - Uncheckpointed `forward` (`--checkpoint_loop 0`) by default with zero-collective `>= 8 GiB` HBM headroom preflight at `(T_pf, B_pf) = stages[-1]` (`dist.all_reduce(MAX)` fallback to `forward_split_ckpt`: `grad_ckpt(_pre) -> _attn -> grad_ckpt(_post)`, `0` attention replays).
  - Five multi-seed / 8xH100-verified `Inkling x MuonH` improvements:
    1. `indep_head = True` (`z_head / sqrt(D)`) + `emb_sqrtD = False` (`z_emb / D`),
    2. `HeadMarginal(mode="args_only", mass=8.0, center="lse0")` non-holdout `<tool_args>` scale-invariant log-marginal bias (`logsumexp(head_bias) == 0.0`), fused in FP32 directly inside our 396-CTA SMEM CE kernel (`0` extra SMEM, `0` `addmm` HBM broadcast),
    3. `SublayerScale(2.0, 0.5)` fused inside `_ATTN_POST` and `_MLP_POST`,
    4. 1D `same1`-isolated `SmearGate` (`+1,025` params, strictly causal and isolated across `<eos>` and batch boundaries; `nanotb/353`),
    5. `BoundaryLexMixV` (`lexmix_mode="boundary8", lexmix_stride=3, lexmix_gate_dim=32, lexmix_gate_bias=-1.5`; `sr-46/inkling2-blexmixv-eq3349@43d068ad`, `nanotb/351`: **`-0.00565` BPB** on 8xH100 `D=1024` Inkling + `52/52` unseen-repo wins): on the `8` mid-block/exit visits `[L2, L5, L8, L11, L14, L17, L20, L23]`, blends contextual `v_raw` with sphere-retracted `NorMuonH` `W_ve(x0)` via `(2*(1-sig)*v_raw + 2*sig*ve)` before `<eos>`-isolated `v_sconv` and `unweighted_rms_norm_f32`.
  - `meta`-device `load()` (`with torch.device("meta"): Inkling2Mini(..., init_weights=False)` + `load_state_dict(..., assign=True)`; `sr-54/static-meta-load@3670bc09`) saving ~`5.5–8.5 s` of Judge 2-phase load wall time.
- **SM90 Hopper Kernel Stack**:
  - `inkling_split_band_attn.py` (Triton near-band `< 1024` with fused 1024-tap relative-lag bias + Hopper FA3 WGMMA far-band `>= 1024` + exact LSE merge),
  - `inkling_static_sconv.py` + `inkling_sconv.py` (4-tap document-isolated causal short convolutions),
  - `inkling_attnres.py` (fused `BlockAttnRes` forward + backward),
  - `cuda_kernels.py` (396-CTA branchless pure-BF16 SMEM CE with L2-cached FP32 `head_bias`, `z_loss = 2e-4`, and async `lm_head` wgrad `reduce_scatter`).
- **Group B Data Efficiency & Anti-Memorization Stack (`train.py`, `extra_rdr.py`, `atomic_tagger.py`, `lexical.py`, `optim_zero1.py`)**:
  - Constant-`N_loc = 32,768` 3-stage curriculum (`S1: 8192x32 [0.00, 0.18] -> S2: 16384x16 [0.18, 0.65] -> S3: 32768x8 [0.65, 1.00]`, `B*T = 262,144`, `0` Inductor recompilations at stage transitions).
  - `IsoHomoCopyTikTok` + dynamic `SystemBodyMacro` (`V = 32,768` exact, 5% raw-BPE `<system>` exposure for hidden-eval transferability).
  - `DynIso-RDR` + `PB-WSD` (`[0.58, 0.78] -> 0.0`, `kappa_target = 1.90, p_max = 0.52`, empty-stub filtered, modal-system canonicalized, deficit-repo prioritized, `ti >= 16` header guard) — **just validated at `#1` `[B][15m-sub10]` (`0.166654` in `845.62 s`, `-0.15468` BPB vs `0`-bin `exp03` at matched `3,376` vs `3,378` steps)**.
  - Unnormalized repo-stratified quality sampler (`score = repo_w[repo_ids] * q_raw`, never dividing by per-repo `mean_q`; `nanotb/353`) + `GoldenPartTile(ctx_warmup=4096)` aligned to `Inkling 2 Mini`'s `5:1` `SWA-1024 : Full-32K` layer windows + `OrphanArgDamp` (`<< 24` collision-free bigram hashing).
  - Compile-away 4-channel `DualSurface` (`InSurface` + `SurfHead`, folded bit-exactly `diff = 0.0` before save) + `HeadMarginal(args_only, mass=8.0, lse0)` + `RowEq-AdamH(0.15)` + `AdamC(wd_emb=0.04)` + annealed `head_dropout=0.03` + step-count-anchored `EDM2 Power-EMA(gamma=1.94)` & post-anneal `Sphere-SWA(swa_start=0.85)` + disjoint `Split-A`/`Split-B` OOS contextual-residual `1/tau*` shrinkage.
