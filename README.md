# `sr-38/exp11-groupb-inkling1p-ust-denseve-hyb-60m` — Zero-Hardcoding UST (`32.25 GB`, 11 Subsets) + `DenseVE-b3` Scalar Value Residual + Zero-Spill `hyb` Attention

## Builds-on & Citations
Builds directly on `sr-38/exp10-groupb-inkling1p-argslse0-xsa-downr-60m@0cc94f10` and combines three independently verified pillars:

1. **Pillar 1 — Group B Data: 100% Zero-Hardcoding Universal Schema Transducer (`extra_stream.py`, `cov >= 0.95`, `32.25 GB` across 11 pure-coverage subsets)**:
   - Infers target tool roles (`EXEC`, `EDIT`, `VIEW`, `CREATE`, terminal role), enum discriminators, exact modal key orderings, workspace root/slug/version suffix, JSON `<tool_response>` unwrapping, and modal response header stripping **purely from statistical/structural properties of `/data/train` at runtime** (verified **0** forbidden hardcoded subset/tool/field/path/language literals via AST audit, `README.md §1.2`).
   - Cuts foreign-schema `<tool_args>` token KL divergence to `/data/train` by **`-26.9%` to `-52.6%`** across non-native subsets (`c1: 1.0678 -> 0.5934`, `c2: 0.9261 -> 0.5872`, `c5: 0.8094 -> 0.5920`).
   - Unlocks **11 pure-coverage (`cov >= 0.95`) thinking subsets (`32.25 GB`, 1.85× `exp10`)** while automatically rejecting partial-coverage subsets (`cov < 0.95`) and non-thinking subsets.
   - Proven in **`exp11b`** (5-arm × 2-seed ablation on 24 strictly unseen `/data/train` repos): `U3_ust_c1245` (`cov >= 0.95`) achieves **`1.88399` (`-0.11300` vs primary-only [2/2], `-0.08322` vs raw extra [2/2])**, lowest memorization gap (`+0.75674`), and lowest seed variance (`std = 0.003`).

2. **Pillar 2 — Architecture: `DenseVE-b3` Scalar-Gated `x0` Value Residual (`model.py`, `dense_ve_mode="b3"`, `+2.36M` params)**:
   - Motivated by **Zhou et al. (2024, `arXiv:2410.17897`, `DIGEST_01.md` §3.8)** (*Value Residual Learning / ResFormer*).
   - Injects `ve_proj(x0) * tanh(ve_gate_bias)` into `v_conv` on every 3rd layer + all global Full-32K layers (`(layer_idx % 3 == 0) or (not is_sliding)` = layers `{0, 3, 5, 6, 9, 11, 12, 15, 17}`, 9/18 layers).
   - Zero-initialized (`tanh(0) = 0`) for exact step-0 identity; `ve_proj` `(256, 1024)` packs directly into the existing `(256, 1024)` PolarExpress-NorMuonH bucket (zero new buckets) and `ve_gate_bias` `(4,)` routes to flat Adam.
   - Proven in **`exp11a`** (6-arm × 2-seed unseen-repo ablation): `M2_dense_ve_b3` cuts unseen-repo `<tool_args>` BPB by **`-0.02987` (`2/2` seeds, 31/48 repos, lowest gap `+0.13864`)** — 5.5× the gain of all-layer DenseVE (`-0.00540`) at half the parameter cost; `Canon-D` falsified (`1/2`, worse `all_bpb` and `gap`).
   - Proven in **`exp11c`** (3-arm × 2-seed gate parameterization check): per-KV-head scalar gate `G0_b3_scalar` (`1.82882`) beats both token-conditioned Adam-routed gates (`G2_b3_adam_2sig`: `1.84729`, `+0.01847 [0/2]`; `G1_b3_adam_tanh`: `1.85309`, `+0.02427 [0/2]`) cleanly 2/2 with zero extra matmul overhead.

3. **Pillar 3 — Group D Speed: `sr-72@a3f0ccec` Zero-Spill `BIAS_MODE="hyb"` + `_BOUNDS_CACHE` (`inkling_attn_fused.py`)**:
   - Merged `sr-72/d-inkling-attn@a3f0ccec` (`BIAS_MODE = "hyb"` default + `_version`-keyed `_BOUNDS_CACHE`) with `exp10`'s `SPLIT_FAR = True`, CUDA-safe `_should_split_far` (never falls back to O(N²) dense torch on CUDA), `precompute_step_bounds`, and `not torch.is_grad_enabled()` fast path.
   - Offline SM90 (`compute_90`) compile confirmed **0 B stack spill** for `_fwd_kernel` (`REG:199 STACK:0`) and `_bwd_dq_kernel` (`REG:230 STACK:0`), and only `24 B` in `_bwd_dkv_kernel`.
