# `sr-25/exp13-b2h30m-inkling1x-k2-holodual-canond`

**Group B — Data Efficiency (`sr-25`, `[B][2h30m]`, `budget.json: {"test_time_adaptation": false}`)**

Heterogeneous **`K = 2` Pure-Static `1-Pass Inkling 2 Mini` + Orthonormal `DCT-II Split-Band FA3`** ensemble (`--target_train_wall 8520.0` inside default `9,000s` speedrun cap, zero TTA, zero copy/pointer modules), fusing the two highest-performing orthogonal `1-pass Inkling 2 Mini` trunks (`HoloDual+noreset` and `Wide-1280D 20Q/5KV blk=6 Canon-D W=2048`) with `x0_mlp_anchor`, power-sharpened Weyl QMC windowing, and 2-fold session/repo-disjoint OOS Hybrid Linear/PoE fusion:

1. **Exclusive `1-Pass Inkling 2 Mini` Heterogeneous `K = 2` Trunk (`loop_num_passes = 1`, `emb_sqrtD = 1`, `x0_mlp_anchor = 0.08`, `SublayerScale(2.0, 0.5)`)**:
   - **Member `m0` (`54%` wall)**: `12L x 1536D`, `inter = 4096`, `24Q/8KV` (`GQA = 3`), `block = 2`, `<eos>`-isolated 4-rate causal `HoloDual` EMA bank (`gammas = (0.0, 0.50, 0.85, 0.96)`, `40 = 5 * 8` `(1536,1536)` & `32 = 4 * 8` `(512,1536)` Muon matrices -> `0%` ZeRO-1 padding) + unbroken `ar_reset_boundary = False`, `W = 1024`, `DCT32(near = 64, freqs = 32, d_rel = 32)`, `Full-32K = [L3, L7, L11]`, `CanonD = 0`, `stride_offset = 0`, `start_ep = 0`, `seed = 1337`.
   - **Member `m1` (`46%` wall)**: `12L x 1280D`, `inter = 3840`, `20Q/5KV` (`GQA = 4`, `32 = 4 * 8` `(320,1280)` KV+VE Muon matrices -> `0%` ZeRO-1 padding), `block = 6`, `ar_reset_boundary = True`, `W = 2048`, `DCT32(near = 128, freqs = 32, d_rel = 32)`, `Full-32K = [L5, L11]`, `CanonD = 1`, `stride_offset = 1`, `start_ep = 3`, `seed = 1438`.
2. **Sphere-Retracted `NorMuonH` Schedule (`--wsd_decay 0.78`) + Power-Sharpened Weyl QMC (`gamma = 2.0, alpha = 0.02`) + Adaptive `UST-13` `extra/`**:
   - Uses OOM-proof 2-stage `16Kx16 -> 32Kx8` (`--stage3_double 0`, `--wsd_decay 0.78`), `--res0_rel 0.10`, power-sharpened Weyl QMC windowing (`w_i = c_i^2.0 + 0.02 * mean(c^2.0)` across primary `train` and dynamic `extra/`), per-member scaled `choose_adaptive_p_extra_peak` cooling `[0.58, 0.78] -> 0.0`, and post-extra `Sphere-SWA` + re-origined `PEMA` (`t_origin = 0.80`).
   - Supports dynamic `README.md §1.2` dataset transfer (`tokens.bin` + `offsets.npy` fast path with DDP rank-0 raw-JSONL fallback when `tokens.bin` is absent, and graceful fallback when `extra/` is absent).
3. **2-Fold Session/Repo-Disjoint OOS Hybrid Linear/PoE (`beta_geo`) Fusion + N1–N6 Crash Guards**:
   - Caches sharded `float16` logprobs (`~25 MiB`/rank) on held-out unseen repo windows after each member's folded `DualSurface` + `J8` MAP `(1/tau*, db*)` calibration, frees 100% of member GPU memory between members, and fits `(weights, beta_geo)` strictly out-of-sample across 2 repo-disjoint folds.
