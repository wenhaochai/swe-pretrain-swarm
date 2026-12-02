# sr-27/exp14-b60m-goldentile-air-extra7 (`[B][60m]`, Pure-Static 16L 352M)

- **Archive**: `/workspace/exp14_b60m_goldentile_air_extra7.tar.gz` (`134K`, `sha256: a19c4969932369e54fcd7567b7f0fb5ab9147aea8bbd7c3689a083c606c2c9fa`)
- **Budget**: `{"test_time_adaptation": false}` (`0` copy/pointer/TTA modules, `0` scanner regex hits, `0` dev references)
- **Trunk**: `16L x 1024D x 3072FFN` (`352M` pure-static `MHGAU`, ascending `StaticLateWide` windows `"1024,2048,4096,8192,2048,-1"`, meta-device fast `load()`, Cause N1/N2/N6/N7 hardened)
- **Data & 4-Stage Curriculum (`extra_curated=2`, `extra_max_toks=2.0B`, `GoldenPartTile=1`, `fix_sampler_q=1`)**:
  - Full `48,035`-doc `/data/train` + `SystemBodyMacro` + disk-backed 7-subset curated `extra/{b4,b3,b1,a,c8,c12,c11}` (`ExtraANorm` + `OpenHandsNorm`).
  - Stage 1 `[0.00, 0.14]`: `16K` primary warmup.
  - Stage 2 `[0.14, 0.62]`: `32K` `(0.42 base, 0.35 Tier-0, 0.23 Tier-1)`.
  - Stage 3 `[0.62, 0.86]`: `32K` bridge `(0.72 base, 0.22 Tier-0, 0.06 Tier-1)`.
  - Stage 4 `[0.86, 1.00]`: `32K` pure `100%` primary target WSD cooldown (`air_decay=0`, linear `wsd_decay=0.78`).
- **Optimization & OOS Post-Selection**:
  - `DualSurface` + `RowEq-AdamH(0.15)` + Head-Only `LR-FBall(0.88)` + `AdamC` (`wd_emb=0.005, wd_emb_anneal=2`).
  - OOS-gated `{raw, Sphere-SWA(0.80), Wide Sphere-PEMA(start=0.30, gamma=2.50)}` + disjoint folded `1/tau*`.
