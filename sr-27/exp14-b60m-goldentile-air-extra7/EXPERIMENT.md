# sr-27/exp14-b60m-goldentile-air-extra7 (`[B][60m]`, Pure-Static 16L 352M)

- **Archive**: `/workspace/exp14_b60m_goldentile_air_extra7.tar.gz` (`141,778` bytes, `sha256: b81e34664f8d8fee7e0198200902936eb82e8ed0db9ea438ec40dc04ed64b792`)
- **Budget**: `{"test_time_adaptation": false}` (`0` copy/pointer/TTA modules, `0` scanner regex hits, `0` dev references, `target_train_wall=3460.0s`)
- **Trunk**: `16L x 1024D x 3072FFN` (`352.44M` pure-static `MHGAU`, explicit 16-layer `StaticLateWide-16L` schedule `"1024,2048,4096,-1,1024,2048,8192,-1,1024,2048,8192,-1,2048,4096,8192,-1"` with `4` full-32K layers at `L=3,7,11,15`)
- **Zero-Hardcoding Runtime `extra/` Discovery & 4-Stage Curriculum (`extra_curated=2`, `extra_max_toks=2.0B`, `GoldenPartTile=1`, `fix_sampler_q=1`)**:
  - 100% `README §1.2`-compliant runtime statistical profiling (`0.61s`) + `0 -> EOF` deterministic `crc32` multilingual header pre-thinning + dynamic empty-`{}` `<tool_args>` demotion (`cat 6 -> 1`) + pre-fork CoW `(ctok, tagger)` sharing.
  - Stage 1 `[0.00, 0.14]`: `16K` primary warmup.
  - Stage 2 `[0.14, 0.62]`: `32K` `(0.42 base, 0.35 Tier-0, 0.23 Tier-1)`.
  - Stage 3 `[0.62, 0.86]`: `32K` bridge `(0.72 base, 0.22 Tier-0, 0.06 Tier-1)`.
  - Stage 4 `[0.86, 1.00]`: `32K` pure `100%` primary target linear WSD cooldown (`air_decay=0`, `wsd_decay=0.78`).
- **Optimization & OOS Post-Selection**:
  - Norm-preserving `MuonH` + `DualSurface` + `RowEq-AdamH(0.15)` + Head-Only `LR-FBall(0.88)` + `AdamC` (`wd_emb=0.005, wd_emb_anneal=2`) + `MTP-AdamC`.
  - 6-candidate geodesic OOS selection across `{raw, sphere, sphere_blend35, sphere_blend55, pema_sphere100, pema_blend35, pema_blend55}` (`ema_start=0.80`, `pema_start=0.30, pema_gamma=2.50`) + disjoint folded `1/tau*`.
