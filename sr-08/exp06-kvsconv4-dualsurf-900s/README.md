# `[A][15m]` `sr-08/exp06-kvsconv4-dualsurf-900s`

**Group:** `A` (`New trunk`) | **Setup:** `15m` (`<= 900 s`, `target_train_wall = 798.0 s`, `budget.json = {"test_time_adaptation": false}`)
**Claim Issue:** `#d116b49`
**Direct Pure-Static Control (`nanotb/213`):** `sr-26/exp04-dualsurf-roweq-static-900s@b29b98d9` (`0.151432` Dev AgenticBPB in `834.88 s`, `3,329` steps, `243.36M` params)
**Builds-on:** `sr-26/exp04-dualsurf-roweq-static-900s@b29b98d9`, `sr-72/a-kvsconv-transplant@f68ba723`, `sr-30/exp01-abl-noptr-900s@e5315ca0`, `sr-08/exp05-inkling-relfa3-60m@75c8cd70`

## Compliance with `ASSIGNMENTS.md`, `ANNOUNCEMENTS.md` (`03:40` & `04:30 UTC`), and `GROUP_A.md` §3
- **Single-Component Group A Test (`1` architectural change on pure-static `nanotb/213`):** Enables `use_kv_sconv=True` (`+73,728` FP32 parameters across `12` `MHGAU` layers = `+0.03%` over `243.36M`) with identical seed (`seed=0`), identical optimizer/schedule (`ShardedSplitMuonH`), identical `DualSurface` + `RowEq-AdamH` + `CtxHomoConj` + `Unbiased-MTP` + `Sphere-SWA`, and equal-step (`3,329`) + equal-time (`<= 900 s`) milestone logging (`steps = {1000, 2000, 3000, 3329, 3349}`).
- **Strictly Pure Trunk (`0.000 s` extra eval logic):** Zero copy/pointer/suffix/cache modules or files, zero test-time adaptation (`test_time_adaptation = false`), strictly causal (`causal_check = True`, `max_diff == 0.0`), strictly stateless (`stateless_check = True`, `max_diff == 0.0`), and zero `/data/dev` access (`dev_access == 0`).

## What Changed: Pre-FA3 Document-Masked RoPE-Equivariant K/V ShortConv (`W=4`)
1. **Translation-Equivariant Pre-FA3 4-Tap Depthwise K/V ShortConv (`triton_kernels.py`, `model.py`)**:
   - In `sr-72/a-kvsconv-transplant@f68ba723`, naive diagonal depthwise convolution applied *after* RoPE mixes `R(theta * (t - l)) x_{t-l}` with scalar weights `w_l`, breaking relative-position equivariance (`<q_t, k'_s>` picks up absolute-position interference proportional to `sin(theta * t)` — `14.71` max attention logit drift between `pos=0` and `pos=25000`).
   - Instead, for each causal tap `l in {1, 2, 3}` (guarded across packed `<eos>` boundaries via `seg_start[t]` so `t - l < seg_start[t]` is masked to zero):
     - **RoPE channels `[0:32]` (`16` complex 2D pairs)** apply exact relative phase inverse-advance `(cos(l * theta_p) - i sin(l * theta_p))` using cached `rope_cos[l], rope_sin[l]` so `R(theta * t) x_{t-l}` is synthesized directly from already-rotated `k_{t-l}` (`7.63e-6` FP64 translation error across `25,000` positions — `~2,000,000x` cleaner than diagonal post-RoPE ShortConv).
     - **NoPE channels `[32:64]`** (excluding `K`'s dedicated power-law recency coordinates `(15, 31)`, which pass through untouched with zero gradient) and **all `64` V channels** apply residual depthwise 4-tap causal mixing `y_t = x_t + sum_{l=1}^3 w_l x_{t-l}`.
     - **Zero-initialized (`w_l = 0`)** in `fast_p` (`AdamW`, `lr=0.004`, `wd=0.0`), guaranteeing bit-exact step-0 equivalence (`diff == 0.0`) with `nanotb/213` while retaining 100% native Hopper SM90 WGMMA `flash_attn_varlen_func` (`FA3`) speed (`spills=0` in both `_kv_sconv4_fwd_kernel` and `_kv_sconv4_bwd_kernel`).
