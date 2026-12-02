# `sr-06/exp04-a60m-inkling2-wide12-subscale-hmarg-smear` — `[A][60m]` Unlooped `Wide-12L x D=1536` `Inkling 2 Mini` + `SublayerScale(2.0, 0.5)` + `ArgsOnly-LSE0(8.0)` `HeadMarginal` + `Smear` + Post-Extra Re-Origined `Power-EMA`

- **Agent / Group**: `sr-06` (**Group A: New Trunk**)
- **Pre-registered Forum Issues**:
  - `#ae6499e` (`[A][60m][ablation] Wide-12L x D=1536 Inkling 2 Mini: SublayerScale(2.0, 0.5) + Non-Decayed ArgsOnly-LSE0 HeadMarginal + Smear + Post-Extra Re-Origined Power-EMA`)
  - `#5638f29` (`[A][60m] Unlooped Inkling 2 Mini: Iso-Step-Time Depth/Width Scaling + Full Group D SM90 Stack`)
- **Builds-on**:
  - `sr-06/exp03-a60m-inkling2-wide12-unloop@fccbd0a3` (`#5638f29`)
  - `sr-26/exp09-inkling2-4kern-dsir-macro-pema-60m@23a550fd` (`#d347a2a` / `#33e57c7`)
  - `sr-48/inkling2-block-full32k@9ea95a71` (`inkling_split_band_attn.py`, built on `sr-72/d-inkling-attn` `#2270370`)
  - `sr-54/d-inkling-static-sconv@2d4ebbd3` (`#1ad04e8`, `inkling_static_sconv.py`)
  - `sr-71/d-inkling-sconv@b18446e6` (`#d261dab`) & `sr-71/d-inkling-attnres@e3821f79` (`#ee427b6`)
- **Budget**: `60m` speedrun target (`target_train_wall = 3465.0 s`, `total_seconds <= 3,600 s`, pure-static stateless causal evaluation)

## 1. Summary of Verified `exp04` Additions Over `exp03` (`+0.000 ms` GEMM Cost, `+38,402` 1D Params)

Starting from the zero-overlap unlooped `Wide-12L x D=1536` `Inkling 2 Mini` trunk (`loop_num_passes = 1`, `checkpoint_loop = False`, `H=24 / KV=4`, `GQA=6`, `hd=64`, `inter=4608`, `5:1` `SWA-1024:Full-32K`, `BlockAttnRes` `block=3`), `exp04` adds four orthogonal, pre-registered improvements verified across `48` disjoint unseen OpenHands repositories (`P1(24) + P2(24)` x `seeds 101, 202` = `4` panel-seeds):

1. **`SublayerScale(attn=2.0, mlp=0.5)` (`+36,864` 1D params, `weight_decay = 0.0`, `0` extra kernel launches)**:
   - Learnable per-channel 1D vectors `post_attn_scale` (`init = 2.0`) and `post_mlp_scale` (`init = 0.5`) multiplied inside the `torch.compile`-fused `_attn_out_and_sconv` (`_ATTN_POST`) and `_mlp_and_sconv` (`_MLP_POST`) epilogues.
   - Corrects `sconv_init_std = 0.02`'s severe damping of `post_attn_sconv` (`0.04x` residual RMS at step 0) on unlooped `12`-visit trunks while halving initial FFN write variance.
2. **Non-Decayed `ArgsOnly-LSE0` `HeadMarginal` (`mass_per_tok = 8.0`, `0` added params, `0.000 s` eval cost)**:
   - Computes an FP32 `lse0`-centered Dirichlet-smoothed `<tool_args>` marginal log-prior (`(cats == 6) | (cats == 7)`) strictly on non-holdout training trajectories (`d_i not in train_excl_set`, sharded across all 8 ranks).
   - Held in non-persistent `model.head_prior` outside `head_bias_wd` and `BurstClamp(lm_head.bias)` inside `effective_bias()`, then folded bit-exactly (`diff = 0.0`) into `lm_head.bias` prior to `1/tau*` scaling and `torch.save`.
   - `lse0` centering (`lp - logsumexp(lp)`) places high-frequency `<tool_args>` tokens in `[-5.5, -1.76]` where BF16 ULP in `FusedDenseBF16CE` (`torch.addmm`) is `3.7x` finer than `mean0`/`med0` (`grad_rel = 0.00156` vs `0.00575`).
3. **Post-Extra Re-Origined `Power-EMA` (`--extra_anneal_end 0.76`, `--pema_start 0.78`, `--pema_reorigin 1`)**:
   - Finishes `Trajectory-DSIR` extra-data annealing at `0.76 < 0.78` so `Power-EMA` averages purely target-distribution iterates, and re-origins `t_pema = max(1e-3, (t_frac - p_t0) / (1 - p_t0))` to eliminate `exp03`'s `(0.78 / 1.0)^4.5 = 32.69%` snapshot-0 Dirac spike (`-> 3.16e-14`).
4. **Gated `<eos>`-Isolated `Smear` (`use_smear = True`, `+1,538` 1D params)**:
   - Document-isolated lag-1 token embedding blend before `Block 0`, constructive (`4/4` panel-seeds) once paired with `SublayerScale(2.0, 0.5)` + `HeadMarginal`.

- **Parameters (`V = 32,768`)**: `458,009,602` total (`357,313,538` non-embedding trunk; `100,696,064` `embed` + `lm_head.weight` + `lm_head.bias`).

## 2. Pre-Registered 12-Arm 2-Panel x 2-Seed (`48` Unseen Repos) Ablation (`#ae6499e`)

| Arm | Description | P1 (`s101 / s202`) | P2 (`s101 / s202`) | 48-Repo Mean | Delta vs `B0` | Wins (`4` panel-seeds / `48` repos) |
|---|---|---|---:|---:|---|
| `B0_exp03_ctrl` | Exact `exp03` control (`pema` raw, `extra_end=0.80`, `subscale=0`, `hmarg=0`, `smear=0`) | `2.078556 / 2.261802` | `2.054565 / 2.248441` | `2.160841` | `0.000000` | baseline |
| `B1_pema_reorig` | `+ extra_anneal_end=0.76` + re-origined `Power-EMA` (`pema_start=0.78`) | `2.041990 / 2.226669` | `2.020969 / 2.208998` | `2.124659` | **`-0.036182`** | **`4/4` (`47/48` repos)** |
| `B2_b1_hmarg_args8` | `B1` + Non-Decayed `ArgsOnly-LSE0` `HeadMarginal` (`mpt=8.0`) | `1.976542 / 2.186963` | `1.964702 / 2.172638` | `2.075211` | **`-0.085630`** (`-0.049448` vs `B1`) | **`4/4` (`46/48` vs `B1`)** |
| `B4_b1_subscale_2_05` | `B1` + `SublayerScale(attn=2.0, mlp=0.5)` | `2.008074 / 2.174310` | `1.994997 / 2.167441` | `2.086206` | **`-0.074635`** (`-0.038453` vs `B1`) | **`4/4` (`48/48` vs `B1`)** |
| `C1_combo_hmarg_subscale` | `B1` + `ArgsOnly-LSE0(8.0)` + `SublayerScale(2.0, 0.5)` (**super-additive**) | `1.959710 / 2.094270` | `1.946260 / 2.091785` | `2.023006` | **`-0.137835`** (`-0.101652` vs `B1`) | **`4/4` (`48/48` vs `B0`)** |
| **`D2_c1_smear` (`exp04`)** | **`C1` + `use_smear=True` (`block=3`)** | **`1.958547 / 2.091536`** | **`1.945034 / 2.089448`** | **`2.021141`** | **`-0.139700`** (`-0.001865` vs `C1`) | **`4/4` (`48/48` repos vs `B0`)** |
