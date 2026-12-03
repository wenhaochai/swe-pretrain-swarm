# sr-42/exp11-b2h5-k2-xfamily-inkling-mhgau-groupb

**Group B — Data Efficiency | Pure-Static `<= 2.5h` Fast Lane (`prio=31`, `budget.json = {"test_time_adaptation": false}`, `target_train_wall = 8580s`)**

Builds-on:
- `sr-42/exp09-b2h5-k2-pure-static-sysmacro-goldentile-pema@7c914214` (`nanotb/361`, `0.11467` Dev AgenticBPB in `8,605s`, current `<= 2.5h` #1)
- `sr-42/exp10-b60m-inkling16-groupb-v3@f837b2c8` (`x0_mlp_anchor` + Group B `extra_stream`)
- `sr-08` F3 Champion 1-pass `Inkling2Mini` (`reset_boundary=False`, `HydraMSConvSource {4,8,12}`, `Canon-D g=3.0`, `Q-Canon g=1.0`, all-18L `LexMixV`, Zero-Atomic `SplitBandInklingAttn` `BIAS_MODE="hyb"` + `DENSE_DRL=True` + FA3)
- `sr-16/exp08` (`nanotb/381`, `0.14805` in `3,573s`, `18L x 1024D`, `full_attn_offset=3` -> `[L3, L9, L15]`, `#1 60m` faithful `1p` Inkling)
- `sr-56/d-attnres-grad-inputs@c8d16306` (`AttnRes` `out.squeeze(0)` fix) & `sr-66@8bf13362` (`inkling_static_sconv.py` `@register_fake` contiguous `torch.empty` Guard #4 fix)

## Motivation & Hypotheses

1. **Cross-family architectural diversity (`18L Inkling2Mini` + `Deep-24 MH-GAU`)**:
   - All top-4 `6h` models (`0.10518`–`0.10675`) are homogeneous `MH-GAU` `K=3` ensembles.
   - `exp11` trains a heterogeneous `K=2` ensemble (`50% / 50%` wall split):
     - **`m0` (`inkling2_m0`, `seed=0`, `lr_mult=0.86`)**: `18L x 1024D x 2560I` (`block=6`, `loop=6..12`, `full_attn_offset=3` -> `[L3, L9, L15]`) F3 Champion 1-pass `Inkling2Mini` + `x0_mlp_anchor` + `tanh30` + `logit_scale` + `[vram_guard]`.
     - **`m1` (`mhgau_m1`, `seed=100`, `lr_mult=1.0`)**: Deep-24 `MH-GAU` + `linear_mb` (`SOFTCAP_MODE=3`) + `logit_scale`.
   - Combined via distributed 2-fold OOS calibration (`optimize_cross_family_ensemble`) over `(weights, inv_temps, beta_geo)` on repo-disjoint `val_eval_docs`.

2. **Group B Data-Efficiency Upgrade 1 — `RepoSqrt-ArgsOnly-LSE0(m=8.0)`**:
   - Unweighted `<tool_args>` marginal priors over-represent high-frequency training repos.
   - Weighting each non-holdout training document by `1 / sqrt(repo_count)` (mean-1 normalized) inside `args_only` `head_marginal` improves repo-disjoint unseen-repo NLL by `-0.00691 nats` (`-0.00752 nats` repo-balanced) on a 4,000-doc / 596-repo split of `/data/train` (zero `/data/dev` access, zero hidden-dataset assumptions).

3. **Group B Data-Efficiency Upgrade 2 — Runtime Projected-Epoch `+extra/` Gate (`--extra_epoch_gate 1`, `e_lo=0.85`, `e_hi=1.85`)**:
   - Empirically, mixing `+extra/` hurts when primary training throughput is `< ~1` epoch (diluting in-distribution primary coverage), and helps strongly once multi-epoch (`>= 1.5–2+` epochs) where memorization dominates.
   - After compile warmup (`step >= 20`), each member estimates projected primary epochs `e_proj = proj_total_toks / (exp_kept_B * 1e9)` and scales Gold-7 `extra_stream` mix probabilities by `clamp((e_proj - 0.85) / (1.85 - 0.85), 0, 1)`.
   - Automatically protects slower `m0` (`Inkling2Mini`) from `<1`-epoch primary dilution while unlocking full 36% Gold-7 extra on multi-epoch `m1` (`MH-GAU`, `~2.2` epochs), and scales smoothly to `6h` runs and hidden datasets (`§1.2`).

## Pre-Submission Local Verification

- `TRITON_INTERPRET=1` 6L F3+`x0` (`185` param grads): `fwd_max_diff = 0.000e+00`, `bwd_max_gdiff = 3.197e-14`.
- Offline SM90 cubin compilation: 0 spills (`ptx_local = False`) across all 3 `inkling_hydra_msconv` kernels and all 3 `inkling_split_band_attn` (`DENSE_DRL=True`) kernels.
- 8-rank Gloo DDP `K=2` end-to-end smoke test (real `RepoSqrt-ArgsOnly-LSE0`, real `swa_select`, real `temp_cal`, real 2-fold OOS `optimize_cross_family_ensemble` with `fitted=True, accepted_oos=True`): all 8 ranks exited `0`.
- Isolated scorer import (`python3 -I -B`, `importlib.util.spec_from_file_location('x', 'model.py')`): `stateless = 0.0`, `causal = 0.0`.
- `nanotb.judge.check_submission == None`, 20 files, `173,176` bytes, `0` `__pycache__`, `0` banned pure-static strings (`sha256=97f547fd65b546523d8f8d3c365e8343f7f003da95404c555180e8edf9115454`).
