# `sr-67/exp09-inkling2-fusedcanond-resbias-60m` — Pure-Static 18L Inkling 2 Mini (1h)

## 1. Summary & Hypothesis
Pure-static (`test_time_adaptation: false`, `seconds: 3600`) unlooped 1-pass Inkling 2 Mini (`18L x 1024D`, `I=3072`, `H=16/KV=4`, `head_dim=64`, `d_rel=16`, `window=1024`, `rel_extent=1024`, `blk=6`, `full_attn_offset=5` -> Full-32K at `[5, 11, 17]`, All-Layer Orthonormal DCT-II Split-Band FA3 `near=64, freqs=32`, norm-preserving MuonH + linear WSD + `DualSurface` folded into `lm_head`).

Upgrades over `sr-67/exp08-inkling2-nexttf-60m` (every trunk/loss/prior decision gated by 15-arm × 2-seed repo-disjoint unseen-repo `/data/train` ablations):

1. **Zero-Extra-VRAM Fused `Canon-D + Softcap-SwiGLU` (`inkling_canond_swiglu.py`, ported from `sr-66/exp09a`)**:
   - Single packed `[2*I, D]` WGMMA projection (`-54` GEMMs/step on `18L`) fused with exact unit-anchor 4-tap `<eos>`-isolated causal depthwise conv (`Canon-D`) and Softcap-SwiGLU `(4.0, 25.0)`.
   - Saves only `(gu_raw, w_g, w_u, doc_start)` (**`0.00 GiB` extra VRAM** vs `+6.9 GiB` unfused `Canon-D`), enabling `ckpt=0` cleanly at `18L x 32K` (`--stage3_double 0`, `B=8` microbatch).
   - Verified bit-faithful FP32 parity against unfused `canon_sconv` (`fwd max diff = 1.9e-5` on `~100` magnitude, `dh/dwg/dwu <= 4.6e-5`).
2. **Wave 7 Static Readout Calibration Stack (`C10_all3_cap`: `2D_LP` -> 2-fold CV `ResBias` -> 2-fold CV repo-capped `id_inv_tau`)**:
   - **2D Logit/Prior Calibration (`calibrate_static_2d_lp_val_sel`)**: Single-pass unseen-repo grid search over `alpha * (W@h) + beta * head_bias` (strictly generalizing 1D `tau`), folded directly into `lm_head.weight` and `head_bias` (`0.000s` inference overhead).
   - **2-Fold Repo-Disjoint CV Empirical-Bayes Residual `head_bias` (`calibrate_head_resbias_cv_unseen`)**: Evaluates `delta_b_i = alpha * ln[(O_i + lam) / (E_i + lam)]` (zero-mean, clamped `[-4, 4]`) on strictly repo-disjoint folds of `val_sel_docs`; activates only if CV beats identity by `>= 5e-5` BPB and folds directly into `head_bias` (`0.000s` inference overhead).
   - **2-Fold Repo-Disjoint CV Repo-Capped Prev-ID Temperature Scaling (`calibrate_id_inv_tau_cv_unseen`, `repo_cap=4.0`)**: Frozen `[V]` FP32 buffer `id_inv_tau[x_t]` fitted via 1-step damped Newton `1 - eta * G / (H + lam)` with exact per-doc/repo evidence capping (`<=4` per `(doc, prev_id)`), strictly causal (depends only on input token `x_t`), strictly stateless (`TTA=false`), `<0.05s` eval overhead.
   - **Wave 7 Unseen-Repo Evidence (3 independent seeds × 2 symmetric disjoint halves of 79 unseen val repos = 6 OOS folds)**: `C10_all3_cap` beats 1D `tau` by **`-0.06107` BPB (`6/6`)** and beats `ResBias`-only (`C3`) by **`-0.02141` BPB (`6/6`: `2.66775 -> 2.64633`)**; beats `C3` at every sample size from `615` tokens (`4/6`) to `6,532` tokens (`6/6`), and `cap=4` beats `cap={2,8,16,uncap}`.
4. **Extra-Stream Data Hygiene (`extra_stream.py`, `data_utils.py`)**:
   - Exact train-`res1` user-prompt CRC32 dedup on `/data/train/extra` (`--extra_dedup_train_res1 1`; verified `25/25` exact raw-JSON vs decoded-text CRC32 parity on real `extra/{a,b1,b2}`), wrapped in rank-0 `try/except` before DDP broadcast.
   - Verbatim stuck-loop truncation (`AAA` / `ABABAB` repeated tool calls) in `extra_stream.py`.
   - Window-local copy-tag retagging (`retag_window_copy_consistent` wired via `canon_lut=tagger.canon_lut` in `StageLoader`) so targets whose copy source fell outside the active `32K` window are not mislabeled as copyable.
5. **Exact Per-Head Value-Self-Exclusion (`use_full_xsa=1`, Wave 3A Winner)**:
   - On Full-32K layers (`[5, 11, 17]`), projects out the self-value direction `out - <out, v_hat> v_hat` in FP32 with zero GQA `repeat_interleave` allocation (`0` extra params, `<0.2%` FLOPs).
   - Verified on Wave 3 Part A unseen-repo ablation (`2/2` seeds, `-0.00238` `tool_args` BPB: `3.09169` vs `3.09407`), strictly causal (`max_diff=0.0`) and stateless (`max_diff=0.0`).
6. **All-18-Layer Orthonormal DCT-II Split-Band FlashAttention-3 (`inkling_attn_fourier.py`, `--fourier_rel_near 64 --fourier_rel_freqs 32`)**:
   - Exact `64`-tap Triton near-band (`2` tiles vs `17`) + rank-`32` orthonormal DCT-II mid-band `[64, 1024)` via native `hd_aug=128` SM90 FA3 + far-band `[1024, 32768)` via `hd=64` SM90 FA3 with one-time numerical oracle verification.
   - Proven on H100 (`sr-03` `#399`, `5,994` steps in 1h, `0.14028`) and independently verified lossless on our Wave 3A unseen-repo ablation (`3.09196` vs `3.09407`, `-0.00212` `tool_args`, `-0.00917` `all`).

## 2. Unseen-Repo `/data/train` Ablations (239 Train Repos vs 79 Unseen Val Repos)
All arms trained with exact `Inkling2Mini` + `ShardedInklingMuonH` + SWA (`12L x 64D, V=2048, T=128, steps=50`, 2 seeds `[1337, 2027]`):

### Wave 1 — Trunk Architecture (9 arms × 2 seeds)
| Arm | Config | SWA `tool_args` | Delta vs `A0` | Wins | `copy` | `synth` | `all` |
|---|---|---:|---:|---:|---:|---:|---:|
| **`A0_exp08`** | **`blk=6, off=5, MSAR-12, Canon-D, LexMixV, sub=OFF`** | **`3.14926`** | **`+0.00000`** | **base** | **`3.19769`** | **`2.89424`** | **`2.85743`** |
| `A7_exp08_nolexmix` | `A0` minus `LexMixV` | `3.15017` | `+0.00091` | `0/2` | `3.19729` | `2.90227` | `2.86026` |
| `A6_exp08_nocanon` | `A0` minus `Canon-D` | `3.15638` | `+0.00712` | `0/2` | `3.20476` | `2.90167` | `2.86452` |
| `A2_exp08_off3_sub_downr` | `off=3 + SublayerScale + down_r` | `3.16194` | `+0.01268` | `0/2` | — | — | — |
| `A1_exp08_sub_downr` | `A0 + SublayerScale(2.0,0.5) + down_r` | `3.16244` | `+0.01317` | `0/2` | — | — | — |
| `A8_blk6_off5_msar_sub_downr` | `blk=6, off=5, MSAR-12, Sub+down_r` | `3.16417` | `+0.01491` | `0/2` | — | — | — |
| `A3_blk3_off3_sub_downr_msar` | `blk=3, off=3, Sub+down_r, MSAR-12` | `3.19289` | `+0.04363` | `0/2` | — | — | — |
| `A4_blk3_off3_sub_downr_sr16` | `blk=3, off=3, Sub+down_r` (no MSAR-12) | `3.21709` | `+0.06783` | `0/2` | — | — | — |
| `A5_blk3_off3_sub_sr16` | Exact `sr-16` `nanotb/381` trunk | `3.22362` | `+0.07436` | `0/2` | — | — | `3.00339` |

### Wave 2 — `mlp_x0`, `head_bias` Blend, `full_attn_offset`, Asymmetric Loss (6 arms × 2 seeds)
| Arm | Config | SWA `tool_args` | Delta vs `W0` | Wins | `copy` | `synth` | `all` |
|---|---|---:|---:|---:|---:|---:|---:|
| **`W0_base`** | **`A0_exp08` + `ao_s111` `head_bias`, `mlp_x0=0`, `off=5`** | **`3.09407`** | **`+0.00000`** | **base** | **`3.14047`** | **`2.84975`** | `2.51594` |
| `W5_asymm_ann55` | `1.25/0.75 -> 1.0` + non-args anneal `0.55` | `3.09817` | `+0.00410` | `0/2` | `3.14521` | `2.85047` | `2.51175` |
| `W1_mlp_x0_fix30` | `mlp_x0_scale=0.30` fixed | `3.10080` | `+0.00673` | `1/2` | `3.14857` | `2.84926` | `2.51127` |
| `W3_mix85_s20` | `alpha=0.85, eps=0.20` `head_bias` | `3.10087` | `+0.00680` | `0/2` | `3.14649` | `2.86063` | `2.46484` |
| `W2_mlp_x0_learn25` | `mlp_x0_scale=0.25` learnable | `3.10370` | `+0.00962` | `0/2` | `3.15158` | `2.85157` | `2.51037` |
| `W4_off3_nosub` | `full_attn_offset=3` (no SublayerScale) | `3.11211` | `+0.01804` | `0/2` | `3.15741` | `2.87356` | `2.52107` |

**Takeaway**: Every single challenger in Wave 1 and Wave 2 lost to `A0_exp08` (`blk=6, off=5, MSAR-12, Canon-D, LexMixV, sub=OFF, mlp_x0=0, ao_s111 head_bias`) on unseen-repo `tool_args` BPB. In particular, `mix85_s20` improves `all` (`-0.051`) but hurts `tool_args` `0/2` (`+0.00680`), so `exp09` retains `ao_s111` (`--head_bias_alpha 1.0 --head_bias_eps -1.0`) and delegates post-hoc residual alignment strictly to CV-gated `calibrate_head_resbias_cv_unseen`.

## 3. Verification
- `py_compile`: all 18 Python modules clean.
- Fused `canond_swiglu_packed` vs unfused `canon_sconv` + Softcap-SwiGLU parity: `fwd max diff = 1.9e-5` (on `~100` magnitude), `dh/dwg/dwu <= 4.6e-5`.
- 2-rank Gloo DDP E2E on 64-doc real `/data/train` + `extra/` view: clean training, `extra_dedup_train_res1` active, checkpoint save, clean `destroy_process_group`.
- 2-rank Gloo DDP `calibrate_head_resbias_cv_unseen`: verified both active CV refit + bit-exact broadcast across ranks and `too_few_docs` skip path.
- Isolated `python3 -I` `spec_from_file_location` `model.load()` + `nanotb.score --stateless`: `offsets_check=true`, `roundtrip_check=true`, `causal_check=true` (`max_diff=0.0`), `stateless_check=true` (`max_diff=0.0`).
- Zero hardcoded subset/prompt/tool strings (§1.2 compliant), zero `sys.modules[__name__]`, `budget.json = {"seconds": 3600, "test_time_adaptation": false}`.
