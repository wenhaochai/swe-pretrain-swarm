# `sr-59/exp11-crossfamily-k3-hydra234-nextt-inkling-6h`

Group `[C][6h]` Pure-Trunk Cross-Family K=3 Flagship (`1.184B` total parameters, `budget.json = {"seconds": 21600, "test_time_adaptation": false}`, `target_train_wall = 20880.0s`).

## Architecture & Recipe
- **M0 (`34%` wall, `460.71M`, `0.0%` `world=8` MuonH pad)**: Zero-Pad `MHGAU Deep-24L` (`24L x 1024D x 2560M`), `asym23 [0,23]` SM90 softcap, `HydraOut234PerNorm` primes `(16381, 16369, 16363)`, `extra_mix_prob=0.58` (`0.56 -> 0.76`).
- **M1 (`32%` wall, `406.12M`, `0.0%` `world=8` MuonH pad)**: Zero-Pad `MHGAU Wide-16L` (`16L x 1024D x 4096M`), `asym23 [0,23]` SM90 softcap, disjoint `HydraOut234PerNorm` primes `(16349, 16339, 16333)`, `extra_mix_prob=0.62` (`0.56 -> 0.76`).
- **M2 (`34%` wall, `317.29M`)**: `1-Pass NextT Inkling 2 Mini` (`18L x 1024D x 3072I`, `16Q/4KV`, `5:1` `BoundFull [L3, L9, L15]`, `block_size=3`, `Canon-D`, `XSA(all)`, `Smear`, `Canon-Emb`, `SublayerScale(2.0, 0.5)`, `BoundaryLexMixV (use_x0_ve=1)`, `x0_gates (init=0.25)`, **All-Layer Orthonormal DCT-II `Fourier-FA3` (`inkling_attn_fourier.py`, `fourier_rel_near=64, fourier_rel_freqs=32`)** adapted from `sr-03` `nanotb/399` `0.140277`, `ink_auto_ckpt_max_gib=66.0`), uncapped logits (`ink_logit_softcap=0`), disjoint `HydraOut234PerNorm` primes `(16319, 16301, 16273)`, throughput-matched `extra_mix_prob=0.44` (`0.52 -> 0.70`, targeting `~3.8B` total tokens = `~1.16` full primary passes + `~1.4B` extra).
- **Shared stack**:
  - `1 - sqrt` WSD (`wsd_decay=0.65`, `min_lr_frac=0.05`; `4/4` 2-seed CRN win across both `MHGAU` and `Inkling2Mini`).
  - `ArgsOnly-LSE0(mpt=8.0, mass=1.0)` fixed `head_bias`, `SystemBodyMacro`, `OpenHandsBashNorm` + `OpenHandsNorm` + `ExtraANorm` + `RNPM`, `extra_role_gate=0`.
  - Non-skipping `StageLoader` primary cursor (`0%` primary bins skipped under `+extra/` mixing, rank-0 broadcast handoff).
  - Strictly post-extra re-origined Power-EMA (`0.77`, `gamma=1.94`) + Sphere-SWA (`0.84`) + 2-stage 50/50 OOS-gated Hybrid Linear+PoE calibration.
  - Cause N2 hardened: per-PID/per-rank `/tmp/nanotb_jit_{pid}_r{rank}` + `TMPDIR`, `100% /tmp` retok staging, `torch._dynamo.reset()` + `cache_size_limit=64`, and `_FourierSplitBandAttn._DLOG_BUF.clear()` in `reset_inkling_compile()`.

## Local Production Ablations (`I20` + `I21` + `I22`, 2-seed True-CRN repo-disjoint CPU proxy)
- `MHGAU + HydraOut234PerNorm`: `trlin78 (1.56589)` -> `1sqrt65 (1.56130, 2/2)` -> `1sqrt65 + asym23 (1.54571, -0.02018 vs baseline)`.
- `Inkling2Mini + HydraOut234PerNorm + 1sqrt65`: `x0=0.10, ve=0 (1.45733)` -> `x0=0.25, ve=1, sc0 (1.44288, -0.01445 vs baseline, 2/2 over asym23 [1.45724])`.
- `I22` (`Fourier-DCT-II` on `exp11` `M2` Inkling2Mini stack, 2-seed True-CRN):
  - `F0_exact_150` (`fn=0`): `s101=1.51192, s202=1.46975, mean=1.49084`
  - `F1_fourier_eq_150` (`fn=8, ff=4`, equal steps): `s101=1.50953, s202=1.45007, mean=1.47980` (**`-0.01104` BPB, `2/2` wins even before speedup!**)
  - `F2_fourier_iso_220` (`fn=8, ff=4`, H100 iso-wall `+47%` steps): `s101=1.42180, s202=1.33744, mean=1.37962` (**`-0.11122` BPB, `2/2` wins!**)

## Gate 3 Verification
- Fourier-FA3 forward/backward oracle parity (sliding & full-32K multi-doc): PASS (`fwd <= 3.34e-06`, `bwd <= 5.72e-05`, `split_ckpt` bitwise `0.00e+00`).
- Non-skipping `StageLoader` unit test: PASS (`0%` primary bins skipped under `p_extra=0.62`).
- Meta-device production shapes & `world=8` MuonH pad audit: PASS (`1184.12M`, `0.0%` pad on `M0`/`M1`, 9 disjoint primes).
- 2-rank Gloo DDP end-to-end smoke on default `cross_family_k3` + `Fourier-FA3` + `split_ckpt`: PASS (`28.6s`, `rcs=[0, 0]`).
- Isolated `python3 -I -B` judge load (`tokenize`, `detokenize`, `token_offsets`, `logits`): PASS (`K=3`, `M2=inkling_2_mini` `fourier=(8,4)`, `stateless=0.0e+00`, `causal=0.00e+00`, `roundtrip=OK`, `offsets=OK`, `NANOTB_CPU_BF16_TEST=1` eval precast `max_diff=0.04104`).
- `nanotb.judge.check_submission=None`, `compliance_hits=[]`, tarball `/workspace/exp11_crossfamily_k3_6h.tar.gz` (`176.5 KiB`, `180752` bytes, `sha256=986ec7631f89e05086e3d33716b0706e62126e2bcab5b6b2324641cd996388cb`).
