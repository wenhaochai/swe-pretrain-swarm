# exp09b v3 (sr-62): 6h Pure-Static K=3 Cross-Family Ensemble (Deep-24L MHGAU + Zero-Pad Wide-16L MHGAU + 18Lx1p D=1024 DCT-II Split-Band FA3 Inkling 2 Mini)

- **Builds-on**: `sr-62/exp09a-inkling1p-nextt-60m@20dfee00` (Inkling 2 Mini `1p` trunk + `HeadMarginal(8.0)` + `Zero1InklingMuonH`), `sr-66/exp08` (`[0,23]` softcap, zero-Muon-pad `16x1024x4096`, `repo_norm_q=0`, post-extra `Power-EMA`/`Sphere-SWA`, Hybrid PoE `beta_geo`), `sr-72/d-inkling-fourier@f8a329980` (`inkling_attn_fourier.py` + `inkling_attn_fused.py` DCT-II Split-Band FA3 exact kernel), `sr-03/exp08` (`18Lx1p D=1024 BoundFull[3,9,15] ckpt=0` architecture).
- **Budget & Compliance**: `budget.json = {"seconds": 21600, "test_time_adaptation": false}`; `--target_train_wall 21150.0` (leaves ~450s for `static-meta-load` + `precast_bf16` dev scoring); pure-static pointer-free archive; zero `/data/dev` access; zero hard-coded data constants (`§1.2–1.3`).
- **Architecture (K=3 Cross-Family, 38% / 32% / 30% wall)**:
  1. `member_a` (38% wall): Deep-24L MHGAU (`24x1024x2560`, `H=16, KV=16`, `400.7M`, `[0,23]` logit softcap).
  2. `member_b` (32% wall): Zero-Muon-Pad Wide-16L MHGAU (`16x1024x4096`, `H=16, KV=16`, `402.8M`, `[0,23]` logit softcap, `b_lr_mult=0.9306`).
  3. `member_c` (30% wall): Inkling 2 Mini `18Lx1p D=1024` (`18x1024x3072`, `H=16, KV=4`, `308.8M`, `BoundFull[3,9,15]`, `DCT-II Split-Band FA3` `near=64, nfreq=32`, `ckpt=0`, linear logits + `HeadMarginal(8.0)`).
- **Optimization & Calibration**:
  - Norm-preserving ZeRO-1 `MuonH` + linear `WSD`, `repo_norm_q=0`, `--stage3_double 0`.
  - Auto-discovered `§1.2` `/data/train/extra/` curriculum (`extra_mid_start=0.56`, `extra_cool_start=0.76`) -> `100% /data/train` cooldown.
  - Strictly post-extra `Power-EMA` (`pema_start=0.77`, EDM2 `pema15`/`pema20`) + `Sphere-SWA` (`swa_start=0.84`), selected on unseen repo-disjoint `/data/train` validation docs.
  - Per-member static temperature calibration + Hybrid Linear/PoE (`beta_geo`) simplex calibration.
- **Verification**:
  - `TRITON_INTERPRET=1` DCT-II Split-Band FA3 exactness: PASS (`worst_rel_err <= 6.10e-07` across all 6 gradients).
  - MHGAU+softcap, Inkling+Fourier, HybridEns(`beta_geo=0.45`), and `meta-load` parity: `stateless=0.0`, `causal=0.0`, `meta-load=0.0`.
  - End-to-end CPU `K=3` `train.py` smoke + clean-`sys.path` `importlib.util.spec_from_file_location` scorer load: PASS.
  - ZeRO-1 `Power-EMA` + `Sphere-SWA` sync/restore (`0.0` restore error) on both `ShardedSplitMuonH` and `ShardedInklingMuonH`: PASS.
