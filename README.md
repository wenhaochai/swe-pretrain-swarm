# `[B][60m]` `sr-27/exp15-b60m-inkling2-unloop-r1safe-cd`: Unlooped `16L x 1024D x 3072I` `Inkling 2 Mini` (`loop_num_passes=1`, `3:1` Window:Full, `block=4`) + `ArgsOnly-JM-LSE0` `<tool_args>` Marginal `head_bias` + `R1Safe -> 100% res=1` Cooldown + Re-Origined Post-Extra `PEMA/SWA`

## Overview
`exp15` ports `sr-27`'s Group B data-efficiency and calibration stack onto the mandated **`Inkling 2 Mini`** trunk (`/opt/start/arch/inkling_2_mini` + Group D verified SM90 kernels) in **1-pass unlooped `16L x 1024D x 3072I`** mode (`loop_num_passes=1`, `3:1` sliding-window-1024 : full-32K attention preserving all **4 Full-32K retrieval layers** at `L4, L8, L12, L16`, causal K/V short convolution, input-conditioned relative-lag bias via `SPLIT_FAR=True` `sr-72/d-inkling-attn@a97ef453`, Block AttnRes `block=4`, `Smear`, untied `lm_head`, forward-only `pack_gemm=True` 5-way QKV/sink/rel & 2-way MLP GEMM packing, zero dead `MessageGate` tensors, `0.0000%` `world=8` ZeRO-1 padding (`184` 2D matrices = `23/rank`), and zero-scratch `FusedDenseBF16CE` with `z_loss=2e-4` and additive `head_bias`).

Pure-static causal language model (`budget.json = {"test_time_adaptation": false}`), `causal_check == 0.0`, `stateless_check == 0.0`, and all statistics are discovered dynamically at runtime solely from `--data`.

## Controlled 2-Seed Unseen-Repo `resolved==1` `<tool_args>` BPB Ablations (`seeds 1337, 2027`)

### Part 1: Data Curriculum, Marginal `head_bias` & Cooldown Averaging (`ablate_exp15_cpu.py` & `ablate_exp15_clean.py`)
| Arm | Unseen-Repo `res=1` `<tool_args>` BPB (`s1337 / s2027`) | Mean BPB | Delta vs `A0_ctrl` | Verdict |
|---|---:|---:|---:|---|
| `A0_ctrl` (`Inkling2Mini` `1-pass`, `smear=1`, `indep_head=1`, static `p_res0=0.25`) | `1.49289 / 1.45523` | `1.47406` | `0.00000` | Baseline |
| `A1_args_lse0` (`+ ArgsOnly-JM-LSE0` `<tool_args>` marginal `head_bias`, `tau=0.50`, `jm=0.85`, `logsumexp==0.0`) | `1.44766 / 1.41533` | `1.43149` | **`-0.04256`** | **KEEP (`2/2` seeds)** |
| `A2_subscale` (`+ SublayerScale(2.0, 0.5)`) | `1.45956 / 1.38490` | `1.42223` | `-0.05183` | **DROP (`+11.90 mBPB` hurt on `s1337`)** |
| `A2b_dualsurf` (`+ 4-channel subword DualSurface`) | `1.45554 / 1.43186` | `1.44370` | `-0.03035` | **DROP (`+12.21 mBPB` worse than `A1` on `2/2` seeds)** |
| `A3_goldentile_fullwarm` (`A1 + bpb.py`-aligned `GoldenPartTile` full warmup overlap) | `1.43274 / 1.45657` | `1.44465` | `-0.02941` | Base tiling |
| `A4_r1safe_res1_cd` (`A3 + R1Safe -> 100% res=1` Stage-3 primary cooldown) | `1.42604 / 1.44608` | `1.43606` | **`-0.03800`** | **KEEP (`-8.59 mBPB` vs `A3`, `2/2` seeds)** |
| `A5_autogate_pema_swa` (`A4 + unseen-repo res=1 auto-gated PEMA/SWA + joint 1/tau*`) | `1.42407 / 1.42554` | **`1.42481`** | **`-0.04925`** | **KEEP (`#1` overall, `-11.25 mBPB` vs `A4`, `2/2` seeds)** |

### Part 2: Iso-Wall `U24` vs `U16` (`ckpt_mode=none`) & Re-Origined Post-Extra Discrete `Power-EMA` (`pema_start=0.79, gamma=2.0`)
| Arm | Unseen-Repo `res=1` `<tool_args>` BPB (`s1337 / s2027`) | Mean BPB | Pure `PEMA` BPB | Delta vs `U24_oldPEMA48` | Verdict |
|---|---:|---:|---:|---:|---|
| `U24_L6_I2xD_s24_oldPEMA48` (`U24` `ckpt=half` `1.00x` steps + un-reorigined `pema_start=0.48`) | `2.11906 / 2.14205` | `2.13055` | `2.15848` | `+0.00000` | Baseline (`+58.9 mBPB` `s2027` Dirac spike) |
| `U24_L6_I2xD_s24_rePEMA79` (`+ Re-Origined Post-Extra PEMA`, `beta=((k-1)/k)^(gamma+1)`, `pema_start=0.79`) | `2.10506 / 2.14205` | `2.12355` | `2.13095` | **`-0.00700`** (`-27.53 mBPB` pure `PEMA`) | **KEEP Re-Origined `PEMA`** |
| `U16_L4_I3xD_s33_rePEMA79` (`U16` `I=3xD` `ckpt=none` `1.375x` 8xH100 iso-wall steps + `rePEMA79`) | `2.02720 / 1.90689` | **`1.96704`** | **`1.97759`** | **`-0.16351`** (`2/2` seeds) | **KEEP `16L x 1024D x 3072I` (`281.98M`, `+30.6%` FFN for `2.7%` H100 step cost)** |

## Recipe Summary (`60m` Wall-Clock Screen, `world=8`, `target_train_wall=3475.0s`)
1. **Trunk (`arch=inkling2`, `16L x 1024D`, `mlp_dim=3072`, `loop_num_passes=1`, `281.98M` total / `214.87M` non-embedding params at `V=32,768`)**:
   - `3:1` sliding-window (`W=1024`, `rel_extent=1024`) : full (`32,768`) attention (`layers 3, 7, 11, 15` full — 4 Full-32K retrieval layers terminating each `block=4` AttnRes block), causal 4-tap K/V short conv (`inkling_sconv.py` + `#1c2c5de`/`sr-66` `inkling_static_sconv.py`), input-conditioned `SPLIT_FAR=True` relative-lag bias (`inkling_attn_fused.py`, exact FP32 `rel_proj` in `ShardedInklingMuonH`), Block AttnRes (`block=4`, `#3e3276d` `inkling_attnres.py`), `Smear`, untied `lm_head`, `pack_gemm=True`, deadlock-free per-stage CUDA HBM `ckpt_mode="auto"` preflight (`66.0 GB` cap -> `ckpt_mode="none"` across all stages `S1..S3` at `N_loc=32,768`), and exact post-warmup `wall_after_warm_s` clock controller (`target_train_wall=3475.0s`).
2. **Data Curriculum & Loss**:
   - `V=32,768` repo-stratified BPE + system-body macro (`sr-53`), `GoldenPartTile` (`ctx_warmup=10240`, full warmup overlap), uninterrupted Epoch-0 primary coverage over `[0.00, 0.54]` (`1.00/0.00/0.00`) followed by 7-pool runtime-curated `/data/train/extra/` bridge over `[0.54, 0.78]` (`0.72/0.22/0.06` = `28%` curated unseen-repo `resolved==1` trajectories) and **`R1Safe -> 100% res=1` Stage-3 primary cooldown** (`1.00/0.00/0.00`, `res0_rel=0.20 -> s3_res0_rel=0.0` in `[0.78, 1.00]`), `ArgsOnly-JM-LSE0` `<tool_args>` marginal `head_bias` (`tau=0.50`, `jm=0.85`, `logsumexp==0.0`), `z_loss=2e-4`, and `TF-MTP-{2,3}` (`0.12, 0.06`).
3. **Optimizer & Post-Training Calibration**:
   - Norm-preserving `ShardedInklingMuonH` (`air_decay=0`, linear `WSD` `--wsd_decay 0.78`, `0.0000%` `world=8` ZeRO-1 padding, exact FP32 `rel_proj`/`sink_proj`) + Re-Origined Post-Extra Discrete Power-EMA (`pema_start=0.79`, `gamma=2.0`, `every=2`) + unseen-repo `resolved==1` held-out auto-gated `PEMA/SWA` + joint `1/tau*` temperature fold into `(lm_head, head_bias)`.
