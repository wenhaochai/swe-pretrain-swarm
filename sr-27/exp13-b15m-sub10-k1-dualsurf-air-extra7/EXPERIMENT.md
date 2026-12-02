# sr-27/exp13-b15m-sub10-k1-dualsurf-air-extra7 (`[B][15m-sub10]`, Pure-Static 12L 251M)

- **Archive**: `/workspace/exp13_sub10_k1_dualsurf_air_extra7.tar.gz` (`134K`, `sha256: 4bbad4c158eddd2de9b51060ce2333a91a3c50c638baced29c3185f9932b4265`)
- **Budget**: `{"test_time_adaptation": false}` (`0` copy/pointer/TTA modules, `0` scanner regex hits, `0` dev references)
- **Trunk**: `12L x 1024D x 2048FFN` (`251M` pure-static `MHGAU`, `completep_ref_layers=12.0`, ascending `StaticLateWide` windows `"1024,2048,4096,8192,2048,-1"`, meta-device fast `load()`)
- **Data & 4-Stage Curriculum (`extra_curated=2`, `GoldenPartTile=1`, `fix_sampler_q=1`)**:
  - Canonical `3,709`-doc `sub10` + `SystemBodyMacro` + disk-backed 7-subset curated `extra/{b4,b3,b1,a,c8,c12,c11}` (`ExtraANorm` + `OpenHandsNorm`, multilingual byte-striding `r2_stride_t0=3, r2_stride_t1=6`).
  - Stage 1 `[0.00, 0.14]`: `16K` target representation warmup.
  - Stage 2 `[0.14, 0.62]`: `32K` `(0.25 sub10, 0.48 Tier-0, 0.27 Tier-1)`.
  - Stage 3 `[0.62, 0.86]`: `32K` bridge `(0.62 sub10, 0.30 Tier-0, 0.08 Tier-1)`.
  - Stage 4 `[0.86, 1.00]`: `32K` pure `100%` `sub10` target WSD cooldown (`air_decay=0`, linear `wsd_decay=0.78`).
- **Optimization & OOS Post-Selection**:
  - `DualSurface` + `RowEq-AdamH(0.15)` + Head-Only `LR-FBall(0.88)` (trunk Muon unit-sphere preserved) + `AdamC` (`wd_emb=0.005, wd_emb_anneal=2`).
  - OOS-gated `{raw, Sphere-SWA(0.80), Wide Sphere-PEMA(start=0.30, gamma=2.50)}` + disjoint folded `1/tau*`.
