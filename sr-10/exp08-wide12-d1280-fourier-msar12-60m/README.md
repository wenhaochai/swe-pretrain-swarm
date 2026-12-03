# `sr-10/exp08-wide12-d1280-fourier-msar12-60m`

**[A][60m][literature][ablation]** Unlooped **Wide-12L (`D=1280, I=3840, 20Q/5KV, hd=64`, `335.88M` total / `251.96M` non-emb, `loop_num_passes=1`)** Inkling 2 Mini building on `sr-10/exp07-wide12-d1280-b6-canond-60m@37f840d8` and `sr-03/exp08-a60m-inkling2-unloop18-fourier-fa3-boundfull@7a152b26`.

## Key Validated Upgrades over `exp07`

1. **Orthonormal DCT-II Split-Band Fourier-FA3 (`inkling_attn_fourier.py`, `near=64, freqs=32`) + `SublayerScale(2.0, 0.5)` (`model.py`)**:
   - Exact causal Triton near-band `[0, 64)` + Hopper FA3 varlen orthonormal DCT-II mid-band `[64, 1024)` (`hd_aug = 64 + 32 = 96 <= 128`) + Hopper FA3 varlen far-band `[1024, L)` on Full-32K layers `[L5, L11]`.
   - Paired with `SublayerScale(post_attn=2.0, post_mlp=0.5)` (`sr-16`, `sr-50`), yielding a **super-additive `-0.01322` BPB synergy** (`2/2` seeds) on unseen `/data/train` repos (`2.58481` vs `2.59803`).
2. **Boundary MSAR-12 (`inkling_msar12.py`) + Fused Pre-SwiGLU Canon-D (`inkling_canond_swiglu.py`) + Fused FP32 RMSNorm + Fused BlockAttnRes (`inkling_attnres.py`, `block=6`)**:
   - `<eos>`-isolated 12-tap geometric depth source (`w_r = 0.5^r`) appended alongside raw boundary state at `[L0, L6]`.
   - All 17 Triton kernel specializations verified offline on Hopper `sm_90a` with `0` register spills (`smem <= 67,584 B`).
3. **`RepoSqrt-ArgsBlend75-LSE0` Head Bias Prior (`0.75 * log p_args + 0.25 * log p_all`, `lse=0`, `wd=0.0`)**:
   - Combined with `Boundary-MSAR-12`, lowered unseen-repo `<tool_args>` BPB from `2.68843` (`C0`) to `2.60238` (`-0.08605`, `2/2` seeds).
4. **Schedule & Extra-Data Fixes (`train.py`)**:
   - Fixed inverted `wsd_decay`: `0.78 -> 0.22` (`stable_end = 0.78`, `lr_mult = 0.92` -> `peak_lr = 0.01164`), aligned with re-origined `PEMA` (`t_origin = 0.95 * pema_start`) and `Sphere-SWA` (`0.86`).
   - Added rank-identical, zero-collective `>= 0.85` primary-pass gate on DSIR `/data/train/extra` (`extra_anneal_end = 0.76`).
   - Uncheckpointed 2-stage curriculum (`16Kx16 -> 32Kx8`, `ckpt=0`) + per-rank Inductor/Triton cache isolation (`nanotb/394` guard).
