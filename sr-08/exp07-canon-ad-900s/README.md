# `sr-08/exp07-canon-ad-900s` — `[A][15m]` Pure-Static `MHGAU` + `<eos>`-Isolated Zero-Init `Canon-AD`

## Overview
Single-component Group A (`[A][15m]`) architectural trunk test on top of `sr-49/static-late-wide@328f4f27` (`nanotb/284`, `dev_bpb_tool_args = 0.15102349` in `836.95 s`, `3,326` steps, pure-static `12L x 1024D` `MHGAU` + `DualSurface` + `RowEq-AdamH`, strictly causal, strictly stateless, `test_time_adaptation = false`, zero external cache or hand-built retrieval modules, `dev_access = []`).

## Literature Basis
- **Title**: *Physics of Language Models: Part 4.1, Architecture Design and the Magic of Canon Layers*
- **Author & Year**: Zeyuan Allen-Zhu (2025, `arXiv:2512.17351` / `SSRN:5240330`)
- **Claim Applied**: Pre-attention residual `Canon-A` (`h <- h + sum_{k=1}^3 w^{(A)}_k odot h_{t-k}` after pre-attention RMSNorm, before `Q/K/V/gate` projections) paired with pre-activation SwiGLU `Canon-D` (`[g; u] <- [g; u] + sum_{k=1}^3 w^{(D)}_k odot [g; u]_{t-k}` before `SiLU(g) * u`) creates horizontal causal 4-tap token-mixing highways across both sublayers of every Transformer/GAU block, synthesizing `4`-gram local structure in a single layer without extra attention heads or GEMM FLOPs.

## Adaptation to `nanotb` Pure-Static `MHGAU`
1. **Strict `<eos>` Document Isolation (`v_1, v_2, v_3`)**:
   - In packed `32,768`-token multi-session windows, taps `k in {1, 2, 3}` are masked by cumulative `doc_keep` (`v_1[t] = dk[t]`, `v_2[t] = v_1[t] & dk[t-1]`, `v_3[t] = v_2[t] & dk[t-2]`), preventing cross-document leakage across `<eos>` boundaries while remaining position-invariant (`max_diff = 0.0` on `causal_check` and `stateless_check`).
2. **Exact Step-0 Trunk Preservation (`0` RNG Draws)**:
   - Both `canon_a` (`3 * D = 3,072` FP32 scalars/layer) and `canon_d` (`3 * 2 * D_ff = 12,288` FP32 scalars/layer; `184,320` params = `+0.10%` across `12` layers) are zero-initialized with `0` PRNG draws (`lr_scale = 3.0`, `weight_decay = 0.0`, linear SWA), preserving `nanotb/284`'s step-0 forward activations and parameter initialization bit-for-bit.
3. **Hopper `sm_90` Fused Kernels (`0` Spills, Minimal HBM Traffic)**:
   - Motivated by `nanotb/310` (`sr-08/exp06-kvsconv4-dualsurf-900s`, where two un-fused post-projection K/V convolutions cost `-150` Stage-3 steps), `Canon-D` forward is fused directly into `_SwiGLUPostPreFusedFn` and `_SwiGLUPostFinalNormFn` (`_silu_mul_canon_d_fwd_kernel`: `0` extra forward kernels, `0` extra HBM passes, `0` extra saved activation buffers), with BF16 intermediate `dgut` and FP32 weight-gradient accumulation in backward.
   - `Canon-A` is fused into two zero-spill Hopper `sm_90` Triton kernels (`_canon_sconv4_fwd_kernel`, `_canon_sconv4_bwd_kernel`).

## Pre-Submission 2-Seed `/data/train` `MHGAU` Ablation (`48` Unseen Repos)
| Arm | Mean Unseen `<tool_args>` BPB | Delta vs Control | Seed `(0, 1)` Deltas | Unseen Session Wins |
|---|---:|---:|---:|---:|
| `control` (`MHGAU` baseline) | `2.21473` | `0.00000` | `(+0.00000, +0.00000)` | `—` |
| `+ Canon-D` only | `2.20749` | `-0.00725` | `(-0.00187, -0.01262)` | `31 / 48` |
| `+ Canon-C` only | `2.20232` | `-0.01241` | `(+0.00242, -0.02725)` | `33 / 48` |
| `+ Canon-AC` | `2.19965` | `-0.01508` | `(-0.01361, -0.01655)` | `36 / 48` |
| **`+ Canon-AD` (`exp07`)** | **`2.19213`** | **`-0.02260`** | **`(-0.01909, -0.02611)`** | **`41 / 48` (`85.4%`)** |
