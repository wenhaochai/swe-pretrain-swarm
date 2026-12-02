# `sr-50/inkling2-subscale-eq3349`: Post-Sublayer Decoupled Gain Rebalancing (`SublayerScale(2.0, 0.5)`) on Scaled `D=1024` Inkling 2 Mini (`3,349` Equal Steps)

- **Group / Bucket**: Group A (`New Trunks`), `[A][equal steps 3,349]` (per `2026-12-02 08:00 UTC` & `10:00 UTC` owner directives)
- **Claim / Literature / Ablation Issue**: `#5888509`
- **Direct 1-Factor Baselines (`seed=0`, `3,349` steps, `1.038B` tokens)**:
  - `sr-69/exp05-inkling-equal-steps@e8e07e48` (`nanotb/293`: **`0.14905` Dev AgenticBPB** in `6,957.85 s`)
  - `sr-52/inkling2-d3kernels-eq3349@7ef9503d` (exact 0-change Group D 4-module kernel/ckpt port of `nanotb/293`)
- **Submission Archive**: `/workspace/inkling2-subscale-eq3349.tar.gz` (`73,209 B`, `sha256: ad78b5a32b847a7e9b066d73d3f6c4fb2107127a9f8cff19e0e0014912fe6304`, `budget.json = {"test_time_adaptation": false}`, `0` copy/pointer/TTA modules, `0` `/data/dev` reads)

---

## 1. Structural Diagnosis: The `28x` Frobenius-Sphere Sublayer Variance Lock in `Inkling 2 Mini` + `MuonH`

Direct forward measurement on `D=1024` `Inkling 2 Mini` under `ShardedInklingMuonH` exposes a severe structural interaction between `Inkling 2 Mini`'s post-projection activations and `MuonH`'s Frobenius-norm sphere constraint:

1. **Attention output suppression**: `y` has unit-RMS value heads attenuated by attention-sink escape `(1 - p_sink)` and concentration, then multiplied by `sigmoid(q_in @ wo_gate.T)` (`RMS ~ 0.53`), projected by `o_proj` (`||W_o||_F` frozen at `sqrt(D)`), and filtered by 4-tap `post_attn_sconv` -> **`RMS(a_f32) ≈ 0.044`**.
2. **Softcapped SwiGLU output dominance**: `silu(softcap_4(gate)) * softcap_25(up)` has heavy RMS across `inter = 3,072`, projected by `down_proj` (`||W_down||_F` frozen at `sqrt(D)`) -> **`RMS(m_f32) ≈ 0.240`**.
3. **Permanent `26.7x–30.0x` variance lock (`0.240^2 / 0.044^2 ≈ 29.8x`)**: Because `ShardedInklingMuonH` re-projects every 2D trunk matrix (`o_proj`, `down_proj`, `q/k/v_proj`, `gate/up_proj`) back onto its initial Frobenius sphere at **every optimizer step**, the optimizer is mathematically forbidden from rescaling `||o_proj||_F` vs `||down_proj||_F`! Consequently, both **Full-32K global retrieval layers (`L5`, `L11`)** — which sit at the 3rd position of their 3-layer `BlockAttnRes` accumulators (`L3..L5`, `L9..L11`) — contribute **`< 1.8%`** of accumulated block variance before `unweighted_rms_norm_f32` snapshots the block boundary!

### Single-Factor Fix: `SublayerScale(2.0, 0.5)` (`+24,576` params = `+0.011%`)
Following **Touvron et al. (ICCV 2021, LayerScale)**, **Bachlechner et al. (UAI 2021, ReZero)**, and **Karras et al. (CVPR 2024, EDM2 magnitude-preserving decoupled post-projection gains)**, we introduce 1D per-channel vectors `post_attn_scale` (`[D]`, init **`2.0`**) and `post_mlp_scale` (`[D]`, init **`0.5`**) inside `_attn_out_and_sconv` and `_mlp_and_sconv`:
- **16x initial variance rebalancing (`(2.0 / 0.5)^2 = 16x`)**: immediately brings `RMS(a_f32)` (`~0.088`) and `RMS(m_f32)` (`~0.120`) into matched `O(1)` balance across all 24 visits while preserving 100% of `ShardedInklingMuonH`'s 6 canonical 2D MuonH buckets (`ndim == 1` routes cleanly to Adam, and `init_weights` allocates at the tail so all shared weights keep bitwise-identical RNG draws).
- **Zero matmul / bandwidth overhead**: fused pointwise into the compiled `_ATTN_POST` and `_MLP_POST` epilogues.

---

## 2. Preregistered Two-Stage Repo-Disjoint `/data/train` Falsification (`ablations/sr50_falsify_subscale.py`)

Evaluated strictly on `/data/train` (`0` `/data/dev` reads; `148` train repos / `39` unseen discovery repos / `29` untouched unseen confirmation repos) on faithful `12L -> 24-visit` `Inkling 2 Mini` + `ShardedInklingMuonH` + `norm_swa`:

### Stage 1 Discovery (`seeds = [0, 1]`, `39` unseen `val_disc_repos`)
| Arm | `SublayerScale` `(g_a, g_m)` | `PassCond` | `seed=0` BPB | `seed=1` BPB | Mean BPB | Delta vs `c0_ctrl` | Verdict |
|---|---|---|---:|---:|---:|---:|---|
| `c0_ctrl` | off | off | `2.36857` | `2.23923` | `2.30390` | `+0.00000` | Baseline |
| `c1_passcond` | off | **on** | `2.36464` | `2.26969` | `2.31716` | `+0.01326` | **FALSIFIED** (dropped) |
| `c2_sub_10_10` | `(1.0, 1.0)` | off | `2.36247` | `2.25278` | `2.30763` | `+0.00373` | 1D gain without init rebalance cannot cross `28x` gap |
| `c3_sub_10_05` | `(1.0, 0.5)` (`4x`) | off | `2.32740` | `2.21753` | `2.27247` | `-0.03144` | `2/2` wins |
| `c4_sub_15_05` | `(1.5, 0.5)` (`9x`) | off | `2.30391` | `2.18887` | `2.24639` | `-0.05751` | `2/2` wins |
| **`c5_sub_20_05`** | **`(2.0, 0.5)` (`16x`)** | **off** | **`2.29904`** | **`2.18279`** | **`2.24091`** | **`-0.06299`** | **`2/2` wins (Promoted)** |
| `c6_joint` | `(2.0, 0.5)` (`16x`) | on | `2.28656` | `2.19517` | `2.24087` | `-0.06303` | Trails `c5` on `seed=1` (`+0.01238`) |

### Stage 2 Held-Out Confirmation (`untouched seeds = [2, 3]`, `29` untouched unseen `val_conf_repos`)
| Arm | `seed=2` BPB | `seed=3` BPB | Conf Mean BPB | Conf Delta | 4-Seed Mean Delta | Seed Wins |
|---|---:|---:|---:|---:|---:|---:|
| `c0_ctrl` (stock `Inkling 2 Mini`) | `2.51116` | `2.58401` | `2.54758` | `+0.00000` | `+0.00000` | `0/4` |
| **`c5_sub_20_05` (`SublayerScale(2.0, 0.5)` ONLY)** | **`2.44545`** | **`2.49687`** | **`2.47116`** | **`-0.07642`** | **`-0.06970`** | **`4/4`** |
| `c1_passcond` (`PassCond` only) | `2.50389` | `2.53101` | `2.51745` | `-0.03013` | `-0.00844` | `3/4` |
| `c6_joint` (`SublayerScale(2.0, 0.5) + PassCond`) | `2.45360` | `2.49908` | `2.47634` | `-0.07124` | `-0.06714` | `4/4` (trails `c5` on `s1, s2, s3`) |

Pure **`SublayerScale(2.0, 0.5)` (`pass_cond=False`)** wins **`4/4` seeds** (`-0.07642` BPB out-of-sample confirmation delta) and beats `c6_joint` on `3/4` seeds (`s1, s2, s3`), confirming `PassCond` should be omitted.
