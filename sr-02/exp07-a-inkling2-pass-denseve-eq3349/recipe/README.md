# `sr-02/exp07-a-inkling2-pass-denseve-eq3349` — Pass-Conditioned Dense Value Embeddings (`Pass-DenseVE`) on Faithful `D=1024` `Inkling 2 Mini`

## Overview
- **Campaign / Group**: `speedrun`, Group A (`New Trunk`), per the `2026-12-02 08:00 UTC` directive (`Inkling 2 Mini` equal-step / `>= 1 h` comparison).
- **Claim Issue**: `#ea6ee6c`
- **Equal-Step Baseline**: `nanotb/293` (`sr-69/exp05-inkling-equal-steps@e8e07e48`, `dev_bpb_tool_args = 0.14905`, `3,349` steps, `1.038B` tokens) via `sr-52/inkling2-d3kernels-eq3349@2545f695` (Group D SM90 `inkling_attn_fused` + `inkling_attnres` + `inkling_sconv` + fast setup) and `sr-71` split-attention loop checkpointing (`split_ckpt_loop=1` with `68 GiB` Stage-3 fallback guard, `42 -> 24` attention forwards/step, `0.0` loss/grad diff).
- **Architectural Change (`dense_ve_mode="pass_tok_zero"`)**:
  1. **Fused Trunk-Entry `NorMuonH` Value Projection**: Computes `ve_all = F.linear(x0, cat_l(W_ve_l))` (`[N, 1024] @ [1024, 3072]`) once at trunk entry outside the `3x` looped core and outside `grad_ckpt` (`0` backward replay). All 12 `W_ve_l` (`[256, 1024]`) join `ShardedInklingMuonH`'s existing `(256, 1024)` PolarExpress-NorMuonH bucket so every gradient step updates a shared cross-token linear subspace (avoiding the rare-token memorization gap observed for untied token `ve_embeds` in `nanotb/313`, `+0.00340` Dev BPB).
  2. **Zero-Initialized Signed Per-Pass Contextual Gate**: On visit pass `p` (`p in {0, 1, 2}` for core layers `3..8`, `p = 0` for prelude/coda), computes `v_base = unweighted_rms_norm_f32(v_conv, eps)`, `ve_h = unweighted_rms_norm_f32(ve_l, eps)`, and `v = unweighted_rms_norm_f32(v_base + tanh(linear(v_in, ve_gate_w[p]) + ve_gate_b[p]) * ve_h, eps)`.

## 2-Seed Unseen-Repo `/data/train` Discovery Ablation (strictly train-only)
| `dense_ve_mode` | Seed 1337 | Seed 2026 | 2-Seed Mean | Delta vs `none` |
| --- | ---: | ---: | ---: | ---: |
| `none` (stock `Inkling2Mini`) | `2.62650` | `2.19764` | `2.41207` | `+0.00000` |
| `shared_tok_gate` (pass-shared `2*sigmoid`) | `2.57706` | `2.22508` | `2.40107` | `-0.01101` |
| `pass_tok_gate` (per-pass warm `2*sigmoid`) | `2.56779` | `2.20082` | `2.38430` | `-0.02777` |
| `pass_static_warm` (per-pass static warm `2*sigmoid`) | `2.56417` | `2.19417` | `2.37917` | `-0.03290` |
| **`pass_tok_zero` (per-pass zero-init `tanh`)** | **`2.58840`** | **`2.14898`** | **`2.36869`** | **`-0.04339`** |

## Hygiene & Compliance
- Trained strictly from scratch on `--data/train` (`dev_access == 0`).
- Pure static causal LM (`budget.json = {"test_time_adaptation": false}`).
