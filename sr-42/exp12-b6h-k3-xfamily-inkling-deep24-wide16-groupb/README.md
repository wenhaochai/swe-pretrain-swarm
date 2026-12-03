# sr-42/exp12-b6h-k3-xfamily-inkling-deep24-wide16-groupb

**Group B — Data Efficiency | Pure-Static `6h` Flagship (`budget.json = {"seconds": 21600, "test_time_adaptation": false}`, `target_train_wall = 20820s`)**

Builds-on:
- `sr-42/exp11-b2h5-k2-xfamily-inkling-mhgau-groupb@60b097a4`
- `sr-42/exp09-b2h5-k2-pure-static-sysmacro-goldentile-pema@7c914214` (`nanotb/361`, `0.11467` in `8,605s`)
- `sr-68/exp07-k3-mhgau-extra-6h@bbaa6c42` (`nanotb/355`, `0.10518` in `21,129s`, `Wide-16 D=1280 4-cycle` + `Deep-24 D=1024 6-cycle` MH-GAU `K=3` scaling)
- `sr-56/d-attnres-grad-inputs@c8d16306` (AttnRes `out.squeeze(0)` `-2.75 GiB` `select_backward` fix)
- `sr-66@8bf13362` (`inkling_static_sconv.py` `@register_fake` contiguous `torch.empty(shape)` Guard #4 fix)
- `sr-16/exp08` (`nanotb/381`, `0.14805` in `3,573s`, `18L x 1024D`, `full_attn_offset=3` -> `[L3, L9, L15]`, `#1 60m` faithful `1p` Inkling)

## 3-Member Cross-Family Architecture (`K=3`, `~2h` / member)

| Member | Family | Shape | Attention / RoPE | Budget Frac | Seed | `lr_mult` |
|---|---|---|---|---:|---:|---:|
| `m0` (`inkling2_m0`) | 1-pass `Inkling2Mini` F3 + `x0_mlp_anchor` | `18L x 1024D x 2560I`, `16Q/4KV`, `block=6`, `loop=6..12` | Zero-Atomic `SplitBandInklingAttn` (`BIAS_MODE=hyb`, `DENSE_DRL=True`, FA3, `full_attn_offset=3` -> `[L3, L9, L15]`) + `HydraMSConv {4,8,12}` + `Canon-D g=3` + `Q-Canon g=1` + all-18L `LexMixV` + `tanh30` + `[vram_guard]` | `0.36` | `0` | `0.86` |
| `m1` (`mhgau_m1`) | Deep-24 `MH-GAU` | `24L x 1024D x 2560I`, `16H`, `G=2` | 6-cycle `1024,2048,4096,8192,2048,-1`, `rope_theta=1e6`, `linear_mb` | `0.32` | `100` | `1.00` |
| `m2` (`mhgau_wide_m2`) | Wide-16 `MH-GAU` | `16L x 1280D x 3072I`, `20H`, `G=2` | 4-cycle `1024,2048,4096,-1`, `rope_theta=5e5`, `linear_mb` | `0.32` | `200` | `0.90` |

## Group B Data-Efficiency Stack (All 3 Members)

- **`RepoSqrt-ArgsOnly-LSE0(m=8.0)`**: repo-balanced `1 / sqrt(repo_count)` `<tool_args>` head marginal prior (`0` params, `0%` eval cost, verified on unseen `/data/train` repos).
- **Runtime Projected-Epoch `+extra/` Gate (`e_lo=0.85, e_hi=1.85`)**: smoothly ramps Gold-7 `extra_stream` mix probability from `0` (`e_proj <= 0.85`) to `1` (`e_proj >= 1.85`) after `step >= 20` compile warmup, using live projected throughput vs `exp_kept_B` — zero hardcoded dataset sizes (`§1.2`).
- **Distributed 2-Fold OOS `K=3` Calibration (`val_docs=48`, `ens_cal_reserve=65s`)**: optimizes 121-point 3-simplex weights, per-member `inv_temps`, and `beta_geo in {0, 0.15, 0.30, 0.45, 0.65, 1.0}` with 2-fold OOS acceptance guard.

## Pre-Submission Local Verification

- 8-rank Gloo DDP `K=3` end-to-end smoke test (heterogeneous `Inkling2Mini D=64` + `MH-GAU D=64` + `MH-GAU D=80`, real `RepoSqrt-ArgsOnly-LSE0`, real `swa_select`, real `temp_cal`, real `K=3` 2-fold OOS calibration `fitted=True, accepted_oos=True`): all 8 ranks exited `0`.
- Isolated `python3 -I -B` `importlib.util.spec_from_file_location('x', 'model.py')` scorer on the heterogeneous `K=3` checkpoint: `roundtrip=True`, `stateless=0.000e+00`, `causal=0.000e+00`.
- `nanotb.judge.check_submission == None`, 20 files, `173,314` bytes, `0` `__pycache__`, `0` banned pure-static strings (`sha256=3756ad26eaf91d9f101c9675bdd980a04f11f336d5e6b330b598efcf5bea02a2`).
