# `exp09_a_inkling2_fourier_lse0_60m`: Unlooped 16L (`3:1` SWA:Full32K, `block=4`) Inkling 2 Mini + 3-Band `IsoNormFourierFA3` + `SublayerScale` + `ArgsOnly-LSE0` (`<= 1h`)

Pure-static causal LM (`test_time_adaptation = false`, `0` copy/pointer/TTA state) for **Group A (`New Trunk`)**:

1. **3-Disjoint-Band `IsoNormFourierFA3` (`fourier_near=128, fourier_nfreq=32, window=1024`) Across All 16 Layers**:
   - Shrinks scalar CUDA-core FMA Triton relative-lag near-band `[0, 128) + sinks` by **`5.7x` in fwd (`3` tiles vs `17`) and `8.0x` in `_bwd_dkv` (`4` tiles vs `32`)** (`0B` SM90 register spill, `BIAS_MODE = "hyb"` zero-atomic dense `d_rel_logits`).
   - Routes mid-band `[128, 1024)` onto **native Hopper WGMMA FlashAttention-3 (`hd_aug = 64 + 64 = 128`, `0` pad columns)** across all 16 layers via unit-column-norm (`cond = 1.000`) trigonometric lag basis `b_iso` (`(896, 64)`), preserving exact `NorMuonH` Frobenius sphere geometry on FP32 `rel_proj.weight` (`(16, 160)`).
   - Routes far-band `[1024, 32768)` onto **native Hopper WGMMA FlashAttention-3 (`hd = 64`)** on the `4` global retrieval layers (`L3, L7, L11, L15`), merged via exact FP32 online log-sum-exp (`fwd_max_diff <= 1.07e-6`, `bwd_max_diff <= 2.10e-5`).

2. **Unlooped `16L x 1024D` Trunk + `SublayerScale(2.0, 0.5)` + `down_proj` Sphere Radius `1/sqrt(6)` + 64-Aligned Fused Projections**:
   - `16` physical layers (`D = 1024, I = 3072, H = 16, KV = 4, hd = 64, loop_num_passes = 1`, `281.75M` total / `214.64M` non-embed, `checkpoint_loop = False` Tier 0).
   - **`0.0000%` `ShardedInklingMuonH` ZeRO-1 shard padding** on `world_size = 8` across all 5 canonical Muon buckets: `{16x(16,160) FP32, 24x(16,1024) FP32, 48x(256,1024), 48x(1024,1024), 48x(1024,3072)}`.
   - 64-aligned horizontal projection fusion (`q+k+v+r`, `q+r`, `gate+up`) cuts per-layer GEMM launches from `7` to `3` while keeping checkpoint state dict keys unchanged.
   - Constant `N_loc = 32,768` 3-stage curriculum: `S1 (16Kx16, ga=1) -> S2 (32Kx8, ga=1) -> S3 (32Kx8, ga=2)`.

3. **Sqrt-Repo-Balanced `ArgsOnly-LSE0` `head_bias` (`mpt=8.0`) + Runtime `extra/` Gate (`r >= 0.90`) + Anti-Memorization**:
   - Frozen FP32 `head_bias` (`logsumexp(head_bias) == 0.0`) fit strictly from `/data/train` `<tool_args>` spans with `1/sqrt(repo_arg_tokens)` balancing + per-doc `mpt=8.0` burst clamp (`-0.15772` unseen-repo BPB in 4-fold ablation; total stack `A9 = 2.89879`, `-0.16170` vs `exp08` control `3.06049`, `4/4` folds, `p = 1.0000`).
   - `CopyTikTok` (`V = 32,768`) + `SystemBodyMacro(4)` + `cat=9` empty-`{}` `<tool_args>` demotion + `DualSurface` (`fold_dual_surface_()`) + runtime projected-primary-coverage gate (`proj_primary_epochs >= 0.90`) on `/data/train/extra/` + Split-A 5-way checkpoint gate (`{raw_final, plain_swa, sph_swa, sph_pema, half_pema}`) + Split-B `1/tau*` calibration.
