# `sr-61/exp07-inkling1x-18l-d1152-supermerge-60m` — `[C][60m]` Unlooped 1-Pass `18L x 1152D` Inkling 2 Mini Supermerge

## Architecture & Recipe Summary
- **Unlooped 1-Pass Inkling 2 Mini Trunk (`18L x 1152D`)** (per owner 15:40 / 16:10 / 17:00 UTC directives):
  - `layers = 18`, `hidden = 1152`, `inter = 3072`, `heads = 18`, `kv_heads = 6` (`3:1` GQA, `head_dim = 64`), `d_rel = 16`, `rel_extent = 1024`, `sconv_kernel_size = 4`, `5:1` SWA-1024 / Full-32K at `L5, L11, L17`, `BlockAttnRes` every `3` layers, `loop_num_passes = 1`, `checkpoint_loop = False` (`~293.5M` non-embed / `~369.0M` total params).
  - `#33e57c7` independent `embed` (`1/D` scale) and `lm_head` (`1/sqrt(D)` scale) initialization.
  - `<eos>`-isolated `Smear` (`sr-11`/`sr-67`), untied 18-layer `NorMuonH` `DenseVE` (`sr-02`, single fused trunk-entry GEMM), zero-init pre-SwiGLU `Canon-D` (`sr-08`, fused Triton `sr61::canon_d` custom op routed to `AdamW` at `3x` LR, `wd=0.0`).
- **Kernel Stack**:
  - `inkling_split_band_attn.py` (`sr-48`): algebraic near-band Triton + far-band FlashAttention2 split-band full-32K attention (`GQA=3` verified).
  - `inkling_static_sconv.py` (`sr-54` + `sr-61`): fused `sr54::static_sconv` and `sr61::canon_d` Triton custom ops.
  - `inkling_sconv.py` + `inkling_attnres.py` (`sr-71`): fused dynamic K/V sconv and BlockAttnRes Triton kernels.
  - `cuda_kernels.py`: Pure-BF16 SMEM `FusedDenseBF16CE` with exact `grad_accum` support (`accum_wgrad`/`finish_wgrad`).
- **Training Recipe (Pure-Trunk, `test_time_adaptation: false`)**:
  - Dual-corpus `SystemBodyMacro` discovery across `/data/train` + `/data/train/extra/*` with pre-BPE macro stripping.
  - `DualSurface` (`InSurface` + `SurfHead`, compile-away folded on export), `BurstClamp-Affine`, `RowEq-AdamH`, `NorMuonH` + linear Clock-WSD + `MomCooldown`, `wd_emb=0.04`, `head_dropout=0.03`.
  - Rotating 1-Win + 2-Tier `Trajectory-DSIR` extra-data mixing + constant-`N_loc = 32,768` 3-stage critical-batch schedule (`ga=2` in Stage 3 -> zero extra HBM, zero Stage-3 recompiles).
  - Sharded EDM2 `Power-EMA` (`sph_pema`) + `swa_wide` + Split-Half OOS `1/tau*` export folding (`0.000s` eval overhead).
