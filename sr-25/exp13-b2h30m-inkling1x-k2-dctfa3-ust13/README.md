# `sr-25/exp13-b2h30m-inkling1x-k2-dctfa3-ust13`

**Group B — Data Efficiency (`sr-25`, `[B][2h30m]`, `budget.json: {"test_time_adaptation": false}`)**

Heterogeneous **`K = 2` Pure-Static `1-Pass Inkling 2 Mini` + Orthonormal `DCT-II Split-Band FA3`** ensemble (`--target_train_wall 8520.0` inside default `9,000s` speedrun cap, zero TTA, zero copy/pointer modules), combining Group B v2.6 data/loss efficiency with 2-fold session/repo-disjoint OOS Hybrid Linear/PoE fusion:

1. **Exclusive `1-Pass Inkling 2 Mini` Heterogeneous `K = 2` Trunk (`loop_num_passes = 1`, `SublayerScale(2.0, 0.5)`)**:
   - **Member `m0` (`52%` wall)**: `16L x 1024D`, `inter = 3072`, `16Q/4KV` (`GQA = 4`), `block = 2` (`8` register-resident `BlockAttnRes` blocks, `0%` ZeRO-1 PolarExpress shard padding on `(1024,1024)` and `(1024,3072)` across 8 GPUs), `W = 1024`, `DCT(near = 64, freqs = 32)`, `4` boundary-aligned Full-32K layers `[L2, L6, L10, L14]` (`25%` global 32K), `CanonD = 0`, `stride_offset = 0`, `start_ep = 0`, `seed = 1337`.
   - **Member `m1` (`48%` wall)**: `12L x 1280D`, `inter = 3840`, `20Q/4KV` (`GQA = 5`), `block = 2`, `W = 2048`, `DCT(near = 128, freqs = 32)`, `3` boundary-aligned Full-32K layers `[L2, L6, L10]`, `CanonD = 1`, `stride_offset = 1`, `start_ep = 3`, `seed = 1438`.
2. **Sphere-Retracted `NorMuonH` Schedule (`--wsd_decay 0.78`) + Adaptive `UST-13` `extra/` + `qmc_prop15` Sampling**:
   - Uses `--wsd_decay 0.78` (`nanotb/399` `0.14028` vs `nanotb/423` `0.15108` forensic validation on sphere-retracted `NorMuonH`) with horizon-adaptive `--extra_p_max -1.0` (`~0.60` peak novel-repo injection cooling linearly `[0.58, 0.78] -> 0.0`) and post-extra `Sphere-SWA` + re-origined `PEMA` (`t_origin = 0.80`).
   - Replaces hard-argmax window selection with **`qmc_prop15` (`cnt + 0.15 * mean_cnt` strictly over unmasked post-`ctx_warmup` spans)** in both `packing_loader.py` (Golden-Ratio QMC across epochs) and `extra_stream.py` (`RankExtraPool.sample_bin`).
3. **2-Fold Session/Repo-Disjoint OOS Hybrid Linear/PoE (`beta_geo`) Fusion + N1–N6 Crash Guards**:
   - Caches sharded `float16` logprobs (`~25 MiB`/rank) on held-out unseen repo windows after each member's folded `DualSurface` + `J8` MAP `(1/tau*, db*)` calibration, frees 100% of member GPU memory between members, and fits `(weights, beta_geo)` strictly out-of-sample across 2 repo-disjoint folds.
