# sr-42/exp11-b2h5-k2-xfamily-v3-prop15-asym23-wsd22-groupb

**Group B — Data Efficiency | Pure-Static `2.5h` (`<= 9,000 s` `prio=31` Fast-Lane) `K=2` Cross-Family v3 Flagship**
(`budget.json = {"test_time_adaptation": false}`, `target_train_wall = 8400s`)

Builds-on: `sr-42/exp13-b6h-k3-xfamily-v3-prop15-asym23-wsd22-groupb`, `sr-42/exp09-b2h5-k2-pure-static-sysmacro-goldentile-pema@7c914214` (`nanotb/361`, `#1 <= 9,000 s` `0.11467` in `8,605.4 s`).

## Architecture & v3 Upgrades (`K=2`, `50% / 50%` split)

- `m0`: `18L x 1p` DCT-II Split-Band FA3 `Inkling2Mini` (`286.65M`, `near=64, freqs=32`, `BoundFull[3,9,15]`, `asym23`, `lexmix=[]`, `SublayerScale`, `Smear`, `Canon-D/AC`, `HydraMem(src0)`).
- `m1`: Deep-24 `MH-GAU` (`457.50M`, `1024D`, `asym23`).
- Shared v3 stack: exact `prop15` proportional arg-dense windowing (primary block-256 + `extra_stream`), `wsd_decay=0.22` (`stable_end=0.78`) + fixed neftune/emb_drop + post-`0.78` `Sphere-SWA`/`Sphere-PEMA`, `res0_rel=0.12`, `sys_macro_strip_bpe=0`, `OpenHandsBashNorm` + 13 genuine-`<think>` `extra/` subsets, `K=2` Hybrid PoE calibration.

## Verification

- 8-rank loopback Gloo DDP `K=2` smoke test: `8/8` ranks exit `0`.
- Isolated `spec_from_file_location('x', 'model.py')` scorer (`beta_geo=0.0` & `0.45`): `stateless=0.000e+00`, `causal=0.000e+00`.
- `nanotb.judge.check_submission == None`, `0` scanner hits, `0` `__pycache__`.
