# `[C][60m]` `sr-60/exp11b-inkling2-noloop18-flagship-60m`

- **Submission SHA256**: `cca37695d7ad0e932cc9aedc342db08a8d8393ea09a6e79ae452702d3e230ca3` (`job #3`, fast lane `<=60m`, `test_time_adaptation=false`)
- **Trunk (`15:10 / 15:40 UTC` Unlooped `Inkling 2 Mini`)**:
  - `18L` unshared physical layers (`loop_num_passes=1`, `D=1024, I=3072, H=16, KV=4, hd=64, d_rel=16, rel_extent=1024`), `310.35M` total / `243.24M` active non-embed parameters, `5:1` sliding-1024 : full-32K (`L5, L11, L17`), `6` `BlockAttnRes` blocks of `3`, zero dead `MessageGate` / `message_queries` parameters.
  - `SublayerScale(2.0, 0.5)` (`post_attn_scale`, `post_mlp_scale`), `<eos>`-isolated Layer-0 `Smear`, and 6-exit `BoundaryLexMixV` (`L2, L5, L8, L11, L14, L17`) applied prior to `v_sconv`.
- **6-Module Group D Exact-Equivalence Hopper SM90 Stack**:
  1. `inkling_split_band_attn.py`: partitions full-32K attention (`L5, L11, L17`) into near band `[m-1023, m]` + sink (Triton) and exact zero-lag-bias far band `[s, m-1024]` (`torch.ops.aten._flash_attention_forward` / `_backward` SM90 WGMMA), merged via exact associative LSE (`logaddexp`), `1.69x-1.76x` faster 32K visits with `stateless_max_diff == 0.0`.
  2. `inkling_static_sconv.py`: `88x` SM90 causal 4-tap depthwise conv on full-32K K/V static branches.
  3. `inkling_sconv.py` + `inkling_attnres.py` + `inkling_ckpt.py` (middle `L6..L11` split-checkpointed without attention replay, verified `0.000e+00` forward & backward diff) + `cuda_kernels.py` (`FusedDenseBF16CE(z_loss=2e-4)`).
- **Data, Optimizer & Post-Extra Averaging**:
  - Runtime-adaptive `CopyTikTok` (`V=32,768`) + top-4 `system_bodies` macros + uncapped `DualSurface` (`InSurface` + `SurfHead`, folded at export for `0.000s` eval cost).
  - Norm-preserving `ShardedInklingMuonH` + `AdamC` (`wd_emb=0.04` scaled by `lr/peak_lr`) + `RowEq-AdamH(0.15)` + `head_dropout=0.03` + `z_loss=2e-4`.
  - Dynamic 9-subset `/data/train/extra/` `ExtraRoleGate` (`[0.58, 0.78] -> 0`) + strictly post-extra Karras `Power-EMA` (`pema_start=0.785, gamma=2.5`) & `Sphere-SWA` (`swa_start=0.84, every=12`) + folded `1/tau*` (`target_train_wall=3465s`).
