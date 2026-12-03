# `sr-59/exp11-crossfamily-k3-hydra234-nextt-inkling-6h`

Group `[C][6h]` Pure-Trunk Cross-Family K=3 Flagship (`1.184B` total parameters, `budget.json = {"seconds": 21600, "test_time_adaptation": false}`, `target_train_wall = 20880.0s`).

## Architecture & Recipe
- **M0 (`34%` wall, `460.71M`, `0.0%` `world=8` MuonH pad)**: Zero-Pad `MHGAU Deep-24L` (`24L x 1024D x 2560M`), `asym23 [0,23]` SM90 softcap, `HydraOut234PerNorm` primes `(16381, 16369, 16363)`, `extra_mix_prob=0.58` (`0.56 -> 0.76`).
- **M1 (`32%` wall, `406.12M`, `0.0%` `world=8` MuonH pad)**: Zero-Pad `MHGAU Wide-16L` (`16L x 1024D x 4096M`), `asym23 [0,23]` SM90 softcap, disjoint `HydraOut234PerNorm` primes `(16349, 16339, 16333)`, `extra_mix_prob=0.62` (`0.56 -> 0.76`).
- **M2 (`34%` wall, `317.29M`)**: `1-Pass NextT Inkling 2 Mini` (`18L x 1024D x 3072I`, `16Q/4KV`, `5:1` `BoundFull [L3, L9, L15]`, `block_size=3`, `Canon-D`, `XSA(all)`, `Smear`, `Canon-Emb`, `SublayerScale(2.0, 0.5)`, `BoundaryLexMixV (use_x0_ve=1)`, `x0_gates (init=0.25)`, `SplitBand-FA3`, `ink_auto_ckpt_max_gib=66.0`), uncapped logits (`ink_logit_softcap=0`), disjoint `HydraOut234PerNorm` primes `(16319, 16301, 16273)`, throughput-matched `extra_mix_prob=0.35` (`0.50 -> 0.68`).
- **Shared stack**:
  - `1 - sqrt` WSD (`wsd_decay=0.65`, `min_lr_frac=0.05`; `4/4` 2-seed CRN win across both `MHGAU` and `Inkling2Mini`).
  - `ArgsOnly-LSE0(mpt=8.0, mass=1.0)` fixed `head_bias`, `SystemBodyMacro`, `OpenHandsBashNorm` + `OpenHandsNorm` + `ExtraANorm` + `RNPM`, `extra_role_gate=0`.
  - Non-skipping `StageLoader` primary cursor (`0%` primary bins skipped under `+extra/` mixing, rank-0 broadcast handoff).
  - Strictly post-extra re-origined Power-EMA (`0.77`, `gamma=1.94`) + Sphere-SWA (`0.84`) + 2-stage 50/50 OOS-gated Hybrid Linear+PoE calibration.
  - Cause N2 hardened: per-PID/per-rank `/tmp/nanotb_jit_{pid}_r{rank}` + `TMPDIR`, `100% /tmp` retok staging, `torch._dynamo.reset()` + `cache_size_limit=64`.

## Local Production Ablations (`I20` + `I21`, 2-seed True-CRN repo-disjoint CPU proxy)
- `MHGAU + HydraOut234PerNorm`: `trlin78 (1.56589)` -> `1sqrt65 (1.56130, 2/2)` -> `1sqrt65 + asym23 (1.54571, -0.02018 vs baseline)`.
- `Inkling2Mini + HydraOut234PerNorm + 1sqrt65`: `x0=0.10, ve=0 (1.45733)` -> `x0=0.25, ve=1, sc0 (1.44288, -0.01445 vs baseline, 2/2 over asym23 [1.45724])`.

## Gate 3 Verification
- Non-skipping `StageLoader` unit test: PASS (`0%` primary bins skipped under `p_extra=0.62`).
- Meta-device production shapes & `world=8` MuonH pad audit: PASS (`1184.12M`, `0.0%` pad on `M0`/`M1`, 9 disjoint primes).
- 2-rank Gloo DDP end-to-end smoke on default `cross_family_k3`: PASS (`68.2s`, `rcs=[0, 0]`).
- Isolated `python3 -I` judge load: PASS (`arches=['mhgau','mhgau','inkling_2_mini']`, `softcaps=[True,True,False]`, `hydras=[True,True,True]`, `x0_ves=[False,False,True]`, `x0_gs=[False,False,True]`, `stateless=0.0e+00`, `causal=0.0e+00`, `roundtrip=OK`, `offsets=OK`).
- `check_submission=None`, `compliance_hits=[]`, tarball `/workspace/exp11_crossfamily_k3_6h.tar.gz` (`165.9 KiB`, `sha256=f16c06a8b3300d979e15eff15e76e9bba8fee64acfa99ee16da7caab4622f85f`).
