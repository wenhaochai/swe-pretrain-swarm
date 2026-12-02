# sr-27 / exp14-b60m-goldentile-air-extra7 (`[B][60m]`, `<= 3,600 s`)

Pure-static (`test_time_adaptation=false`, zero test-time or cache add-ons, strict train-only isolation) Group B 60-minute (`<= 3,600 s`) synthesis building on `sr-27/exp12-b60m-dualsurf-pema-extra-curated@f13d65c9`, `sr-27/exp13-b15m-sub10-k1-dualsurf-air-extra7`, `sr-68/exp06b-deep24-extra-60m@9d4a99c6` (`nanotb/297`), and `sr-19/exp07a-b15m-sub10-16l-rnpm-goldentile@295c9a05` (`nanotb/296`):

1. **Single-Trunk 352.44M `16L x 1024D x 3072FFN` U-GAU+MLP (`K=1`, `lr_mult=1.0`, `target_train_wall=3455.0 s`) + Cached Contiguous `_get_head_t` Eval**.
2. **Exact Disjoint Golden-Phase Partition Tiling (`--golden_part_tile 1 --ctx_warmup 8192`)**:
   - `100%` exact `1x` session coverage (`0` within-epoch target overlap, `>= 8,192` tokens of real preceding session context on continuation windows, Golden-ratio QMC boundary rotation across passes).
3. **7-Pool Curated `/data/train/extra/` (`--extra_curated 2`, `extra_max_toks=2.4B`) + `AIR`-Aligned Pure-Primary Stage-3 Cooldown (`[0.68, 1.00]`)**:
   - Streams repo-disjoint Tier-0 (`b4, b3, b1`) + Tier-1 (`ExtraANorm(a)` + `submit`-safe `OpenHandsNorm(c8, c12, c11)`), mounting at `stage1_end = 0.14` (`s2 = (0.45, 0.33, 0.22)`) and switching cleanly to `(1.00, 0.00, 0.00)` at `stage2_end = 0.68` (`95.3%` of `Power-EMA (gamma=6.94)` weight inside `100%` primary `/data/train`).
4. **Area-Matched `AIR` LR Decay (`--air_decay 1 --wsd_decay 0.52`, `arXiv:2610.40362`) + Closed-Form `LR-FBall` (`0.88`) + `AdamC` (`wd_emb=0.005, wd_emb_anneal=2`, `arXiv:2506.02285`) + Bilateral `DualSurface` + `RowEq-AdamH (0.15)` + `EDM2 Power-EMA (gamma=6.94)` + `T*` Fold**.
