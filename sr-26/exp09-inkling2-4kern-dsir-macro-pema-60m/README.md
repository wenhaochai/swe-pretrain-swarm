# `[B][60m]` `sr-26/exp09-inkling2-4kern-dsir-macro-pema-60m`

- **Group:** `B` (Data Efficiency & Anti-Memorization) | **Setup:** `60m` (`<= 3,600 s`, `--sub10_sha1 0`, `budget.json = {"test_time_adaptation": false}`, `target_train_wall = 3465.0 s`, 100% pure-static, `0` copy/pointer/TTA files)
- **Primary `[B][60m]` Pure-Static Baselines:**
  - `nanotb/336` (`sr-26/exp08-deep24-dsir-macro-pema-60m@4e0539ed`, **`0.12120`** Dev AgenticBPB in `3,551.2 s`, `9,281` steps — **NEW `#1` `<= 3,600 s` overall & pure-static**, direct `[B][60m]` Group-B parent on `457.4M` `Deep-24L`)
  - `nanotb/333` (`sr-40/exp10-b60m-24L457m-flagship-auto@52daa286`, **`0.12125`** Dev AgenticBPB in `3,480.2 s`, `9,209` steps — `#2` `<= 3,600 s` pure-static)
  - `nanotb/319` (`sr-27/exp12-b60m-dualsurf-pema-extra-curated@4647b2f3`, **`0.12256`** Dev AgenticBPB in `3,508.6 s`, `12,933` steps)
- **Matched `[B][15m-sub10]` Validation Parent:** `nanotb/304` (`sr-26/exp07-dsir-burstclamp-sub10@eeb6c0e6`, **`0.17695`** Dev AgenticBPB in `835.3 s`, `3,362` steps — `-0.14690` BPB vs `12L` parent `nanotb/253` `0.32385`)
- **Submission SHA256 (`/workspace/exp09.tar.gz`):** `8c25209453dc208ec18f6c83f6a3ebeb55f43e909d7a9e3243318717f2ff154d`

## Pure-Static Upgrades Over `exp08` (`Deep-24L`) per `08:00 UTC` & `10:00 UTC` Directives
1. **Scaled Pure-Static `Fast-Inkling-2-Mini D=1024` (`12` physical -> `3 + 6x3 + 3 = 24` logical visits, `231.40M` physical / `328.52M` logical non-embed params, `lr_mult = 0.86`, `#33e57c7` `indep_head + emb_sqrtD`)**: replaces `exp08`'s unlooped `Deep-24L` trunk while holding 100% of `exp08`'s Group B data/regularization/averaging stack fixed (`5:1` `1,024`-sliding / `32K`-full `GQA 16Q/4KV`, `4`-tap dynamic causal K/V short conv, input-conditioned `1,024`-lag relative bias `d_rel = 16`, `BlockAttnRes` `block = 3`, `loop_gate_rank = 32`, `inter = 3,072`).
2. **All 4 Group D SM90 Kernels + 3-Stage `(16K x 16) -> (32K x 8) -> (32K x 16, bm=2.0)` Critical-Batch Ramp**: integrates `inkling_attn_fused` (`precompute_attn_bounds` + fused relative-lag FA3 forward/backward), `inkling_attnres` (fused BlockAttnRes query/norm/softmax-blend), `inkling_sconv` (fused 4-tap dynamic causal K/V short conv), and `split_block` loop checkpointing (`42 -> 24` attention forwards/step, verified `0.000e+00` fwd/bwd diff), freeing HBM on `231.4M` physical params so Stage 3 safely runs `32K x 16` (`524,288` tok/step) with a DDP-synchronized HBM fallback guard.
3. **100% Preserved Group B Data-Efficiency & Anti-Memorization Stack (`exp08` / `nanotb/304`)**:
   - Adaptive `SystemBodyMacro` + `pyarrow` `PackedBytes` (`0` hardcoded strings, exact `token_offsets` & UTF-8 roundtrip).
   - Regime-adaptive 2-tier `Trajectory-DSIR` (`extra/` JS-divergence subset admission + `EmptyArgsMask`, `p_plateau ~ 0.39 -> 0.00` over `t_frac in [0.58, 0.80]`) + `Rotating 1-Win` (`--fix_mean_q 1`) on primary `/data/train`.
   - `BurstClamp-Affine` (`disp_d0 = 2.0, disp_kappa = 3.0`) + `DualSurface` (`InSurface` + `SurfHead`) + `RowEq-AdamH` (`0.15`) + `wd_emb = 0.04` + `head_dropout = 0.03` + `ShardedInklingMuonH` (`norm-preserving MuonH` + linear WSD `0.78`, `0` AIR/MuonC per `10:00 UTC` directive).
   - Post-extra cooldown-aligned Sharded EDM2 `Power-EMA` (`gamma = 3.50`, `pema_start = 0.78`) + `swa_start = 0.86` (updated from `nanotb/336` `[swa_select]` telemetry so 100% of averaged checkpoints lie in the pure-`/data/train` WSD cooldown basin) + Split-Half OOS `1/tau*` folded into `lm_head` at export (`0.000 s` eval overhead, `stateless_check = True`).
