# `sr-25/exp14-b6h-inkling1x-k3-dctfa3-ust13`

**Group B — Data Efficiency (`sr-25`, `[B][6h]`, `budget.json: {"seconds": 21600, "test_time_adaptation": false}`)**

Heterogeneous **`K = 3` Pure-Static `1-Pass Inkling 2 Mini` + Orthonormal `DCT-II Split-Band FA3`** flagship ensemble (`--target_train_wall 20820.0` inside `21,600s` cap, zero TTA, zero copy/pointer modules), combining Group B v2.6 data/loss efficiency with 2-fold session/repo-disjoint OOS Hybrid Linear/PoE fusion:

1. **Exclusive `1-Pass Inkling 2 Mini` Heterogeneous `K = 3` Trunk (`loop_num_passes = 1`, `SublayerScale(2.0, 0.5)`, `0%` ZeRO-1 PolarExpress Shard Padding)**:
   - **Member `m0` (`39%` wall)**: `24L x 1024D`, `inter = 3072`, `16Q/4KV` (`GQA = 4`), `block = 3` (`8` register-resident `BlockAttnRes` blocks), `W = 1024`, `DCT(near = 64, freqs = 32)`, `4` boundary-aligned Full-32K layers `[L3, L9, L15, L21]`, `CanonD = 0`, `stride_offset = 0`, `start_ep = 0`, `seed = 1337`.
   - **Member `m1` (`35%` wall)**: `16L x 1280D`, `inter = 3840`, `20Q/4KV` (`GQA = 5`), `block = 2` (`8` blocks), `W = 2048`, `DCT(near = 128, freqs = 32)`, `4` boundary-aligned Full-32K layers `[L2, L6, L10, L14]`, `CanonD = 0`, `stride_offset = 1`, `start_ep = 2`, `seed = 1438`.
   - **Member `m2` (`26%` wall)**: `16L x 1024D`, `inter = 3072`, `16Q/4KV` (`GQA = 4`), `block = 2` (`8` blocks), `W = 2048`, `DCT(near = 128, freqs = 32)`, `4` boundary-aligned Full-32K layers `[L2, L6, L10, L14]`, `CanonD = 1`, `stride_offset = 2`, `start_ep = 5`, `seed = 1539`.
2. **Sphere-Retracted `NorMuonH` Schedule (`--wsd_decay 0.78`) + Adaptive `UST-13` `extra/` + `qmc_prop15` Sampling**:
   - Uses `--wsd_decay 0.78` (`nanotb/399` `0.14028` vs `nanotb/423` `0.15108` forensic validation on sphere-retracted `NorMuonH`) with horizon-adaptive `--extra_p_max -1.0` (`~0.66` peak novel-repo injection cooling linearly `[0.58, 0.78] -> 0.0`) and post-extra `Sphere-SWA` + re-origined `PEMA` (`t_origin = 0.80`).
   - Replaces hard-argmax window selection with **`qmc_prop15` (`cnt + 0.15 * mean_cnt` strictly over unmasked post-`ctx_warmup` spans)** in both `packing_loader.py` and `extra_stream.py`.
3. **2-Fold Session/Repo-Disjoint OOS Hybrid Linear/PoE (`beta_geo`) Fusion + N1–N6 Crash Guards**:
   - Caches sharded `float16` logprobs (`~25 MiB`/rank) on held-out unseen repo windows after each member's folded `DualSurface` + `J8` MAP `(1/tau*, db*)` calibration, frees 100% of member GPU memory between members, and fits `(weights, beta_geo)` strictly out-of-sample across 2 repo-disjoint folds.
