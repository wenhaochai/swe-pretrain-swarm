# `exp09_a_inkling2_fourier_lse0_60m`: Unlooped 16L (`3:1` SWA:Full32K, `block=4`) Inkling 2 Mini + 3-Band `IsoNormFourierFA3` + Unbroken-Residual `Boundary MSAR-12` (`nb7`) + `SublayerScale` + `ArgsOnly-LSE0` (`<= 1h`)

Pure-static causal LM (`test_time_adaptation = false`, `0` copy/pointer/TTA state) for **Group A (`New Trunk`)**:

1. **3-Disjoint-Band `IsoNormFourierFA3` (`fourier_near=128, fourier_nfreq=32, window=1024`) Across All 16 Layers**:
   - Shrinks scalar CUDA-core FMA Triton relative-lag near-band `[0, 128) + sinks` by **`5.7x` in fwd (`3` tiles vs `17`) and `8.0x` in `_bwd_dkv` (`4` tiles vs `32`)** (`0B` SM90 register spill, `BIAS_MODE = "hyb"` zero-atomic dense `d_rel_logits`).
   - Routes mid-band `[128, 1024)` onto **native Hopper WGMMA FlashAttention-3 (`hd_aug = 64 + 64 = 128`, `0` pad columns)** across all 16 layers via unit-column-norm (`cond = 1.000`) trigonometric lag basis `b_iso` (`(896, 64)`), preserving exact `NorMuonH` Frobenius sphere geometry on FP32 `rel_proj.weight` (`(16, 160)`).
   - Routes far-band `[1024, 32768)` onto **native Hopper WGMMA FlashAttention-3 (`hd = 64`)** on the `4` global retrieval layers (`L3, L7, L11, L15`), merged via exact FP32 online log-sum-exp (`fwd_max_diff <= 1.07e-6`, `bwd_max_diff <= 2.10e-5`).

2. **Unlooped `16L x 1024D` Trunk + Unbroken Residual (`ar_reset_boundary=False`) + `<eos>`-Isolated `Boundary MSAR-12` (`msar_mode="nb7"`) + `SublayerScale(2.0, 0.5)` + `down_proj` Sphere Radius `1/sqrt(6)`**:
   - `16` physical layers (`D = 1024, I = 3072, H = 16, KV = 4, hd = 64, loop_num_passes = 1`, `281.79M` total / `214.68M` non-embed, `checkpoint_loop = False` Tier 0).
   - **Unbroken Residual Highway + Dual-Source `<eos>`-Isolated `Boundary MSAR-12` (`nb7`)**: preserves unbroken cross-boundary `block_residual` (`-0.01598` unseen-repo `<tool_args>` BPB, `4/4` folds) and appends 12-tap dyadic (`0, 2^{-1}, ..., 2^{-11}`) `<eos>`-isolated `unit_msar_12tap` sources at boundaries `(L0, L4, L8)` (`-0.00698` on top, `-0.02300` combined, `4/4` folds), keeping `nb_max = 7 -> kp = 8, w = 32` (`0` SM90 register spills in `inkling_attnres.py`).
   - **`0.0000%` `ShardedInklingMuonH` ZeRO-1 shard padding** on `world_size = 8` across all 5 canonical Muon buckets: `{16x(16,160) FP32, 24x(16,1024) FP32, 48x(256,1024), 48x(1024,1024), 48x(1024,3072)}` (`msar_w12` `(12, 1, 1024)` routed to `non_2d` Adam).
   - 64-aligned horizontal projection fusion (`q+k+v+r`, `q+r`, `gate+up`), `z_loss = 0.0`, and constant-`N_loc = 32,768` (`ga = 1`) schedule (`S1: 16Kx16 -> S2/S3: 32Kx8`) with CPU-offloaded ZeRO-1 spike rollback (`nanotb/401` guard) and pre-`torch` `/tmp` JIT cache isolation (`nanotb/394` guard).

3. **Sqrt-Repo-Balanced `ArgsOnly-LSE0` `head_bias` (`mpt=8.0`) + Runtime `extra/` Gate + Anti-Memorization**:
   - Frozen FP32 `head_bias` (`logsumexp(head_bias) == 0.0`) fit strictly from `/data/train` `<tool_args>` spans with `1/sqrt(repo_arg_tokens)` balancing + per-doc `mpt=8.0` burst clamp. Across Wave 1 + Wave 2 controlled 4-fold unseen-repo `/data/train` ablations (zero dev-split reads), cumulative gain over `exp08` is **`-0.18470` `<tool_args>` BPB (`8/8` fold wins)**.
   - `CopyTikTok` (`V = 32,768`) + `SystemBodyMacro(4)` + `cat=9` empty-`{}` `<tool_args>` demotion + `DualSurface` (`fold_dual_surface_()`) + dual runtime primary-epoch gate (`actual_primary_epochs >= 0.90` & `proj_primary_epochs >= 1.15`, skipping `extra_stream.py` spawn on `<= 1h` runs) + `<1.35`-epoch anti-noise Split-A gate + Split-B `1/tau*` calibration.
