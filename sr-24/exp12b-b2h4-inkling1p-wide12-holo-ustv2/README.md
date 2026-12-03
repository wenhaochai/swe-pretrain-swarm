# `exp12_2h4` (`[B][2.4h]`, `sr-24`): Wide-12 `Inkling 2 Mini` (`12L x 1536D`) + `HoloDual` + `NoReset` + `HydraSrc0` + `DenseVE-b3_9` + `UST-v2` Data-v2.6

## Overview
From-scratch, pure-static (`budget.json = {"test_time_adaptation": false}`) 2.4-hour Fast-Lane `[B][2.4h]` speedrun submission (`target_train_wall = 8480.0 s`, `<= 9,000 s` Fast-Lane) uniting the `#1` Group A `Wide-12L x D=1536` `Inkling 2 Mini` trunk (`sr-06/exp05-a60m-inkling2-wide12-holo-noreset-fourier-boundfull@99623e55`, `nanotb/447`: `0.137631` in `total_seconds = 3,515.19 s`, `5,859` steps) with Group B's `2/2`-seed verified **Data-v2.6 + `HydraSrc0` + `DenseVE-b3_9` + `RepoSqrt` `ArgsOnly-LSE0(8.0)`** stack (cf. `sr-43/exp16-b60m-inkling1p-fourier-xsa-autoextra-clean@3c7ad2cf`, `nanotb/453`: `0.136158` in `total_seconds = 3,471.57 s`, `-0.01284` BPB over primary-only `12L x 1024D` `nanotb/364`):

1. **Wide-12 `Inkling 2 Mini` Trunk (`12L x 1536D`, `inter = 4608`, `24Q / 4KV`, `hd = 64`, `474.17M` total / `373.50M` non-embed)**:
   - **Block-Boundary Full-32K Attention (`L3, L9`) + `BlockAttnRes(block = 3, ar_reset_boundary = False)` + `<eos>`-Isolated `HoloDual` Causal 4-Rate EMA (`inkling_holo_ema.py`)**: Unbroken token-wise depth-attention residual flow across all 4 depth blocks + 4 causal multi-rate EMA bank projections (`gammas = (0.0, 0.50, 0.85, 0.96)`), giving `40` `(1536, 1536)` MuonH matrices (`5 x 8`, `0%` ZeRO-1 shard pad) and `24` `(256, 1536)` K/V matrices (`3 x 8`, `0%` shard pad).
   - **Packed WGMMA Projections (`use_pack_gemm = 1`) + SM90 `Fourier-RelLag` (`Near-64` + `32`-freq DCT-II FA3) + Zero-Recompile 2-Stage `16K -> 32K` (`N_loc = 32,768` constant)**: Constant per-GPU token count across Stage 0 (`16384 x 16`, `t in [0.00, 0.18)`) and Stage 1 (`32768 x 8`, `t in [0.18, 1.00]`) with `uncompiled_blocks()` during variable-length holdout evaluations (`0` dynamic-shape Inductor recompiles).
   - **Canonical-Surface `HydraSrc0` `{2,3}`-gram Depth Source (`--ngram_inject source`) + `DenseVE-b3_9` (`L3, L9`)**: `<eos>`-isolated hashed canonical `{2,3}`-gram depth source (`rows = 16,384`, `dim = 64 x 2`, `heads = 2`, `0` score latency overhead) + gated value residual injection at both Full-32K retrieval anchors (`L3, L9`).

2. **Group B Zero-Hardcoding Data-v2.6, Anti-Memorization & Trajectory Calibration**:
   - **Smoothed Proportional `<tool_args>` Windowing (`--win_sample_mode prop_exact --win_prop_alpha 0.15`) + Window-Scoped `c7 -> c6` Continuation Demotion (`--window_retag_c7 1`)**: Eliminates non-stationary multi-window greedy bias on `>32K` trajectories (`-0.14453` unseen-repo `/data/train` BPB across `2/2` seeds in paired ablation `A1 vs A0`).
   - **Plan-Weighted `RepoSqrt` `ArgsOnly-LSE0(mpt = 8.0)` Frozen Logit Prior (`head_bias`)**: Inverse-sqrt repo-frequency debiased `<tool_args>` log-prior (`logsumexp(head_bias) == 0.0`, `0` step-0 Z-loss; `-0.02665` BPB across `2/2` seeds in `A4a vs A1`).
   - **Runtime `UST-v2` `/data/train/extra` Curation + Pass-Budgeted Scaling (`extra_stream.py`, `README.md §1.2` & `§1.3` compliant)**: Runtime genuine-`<think>` subset discovery (`--extra_require_think 1 --extra_min_think_rate 0.02`), byte-trigram DSIR log-odds subset weighting, per-task CRC32 deduplication (`cap = 2`), anti-loop tail truncation, Muennighoff pass-budgeted `extra/` mix scaling (`--extra_budget_scale 1`), and clean `0.76 -> 0.78` queue flush into pure-primary `WSD(0.78)` cooldown (`tier_a = 0.50 -> 0.48`, `res0_rel = 0.12 -> 0.10`).
   - **Schedule-Aligned `Sphere-SWA` + EDM2 Power-EMA (`gammas = (6.94, 12.0, 16.97)`) + BEMA + `DualSurface` Fold + OOS `1/tau*`**: Evaluated on repo-disjoint `val_sel` (`CAT_ARGS` byte-weighted BPB) and folded into a single pure-static checkpoint (`score_seconds ~ 48-54 s`).

## Paired Unseen-Repo `/data/train` Ablation Summary (`0` `/data/dev` reads)
- `A0` (`exp11` control): `s42 = 1.57615, s137 = 1.63670` (`mean = 1.60642`)
- `A1` (`+ PropExact(0.15) + Data-v2.6 + BoundFull`): `s42 = 1.42348, s137 = 1.50032` (`mean = 1.46190`, **`-0.14453`**, `2/2` seeds)
- `A4a` (`+ Plan-Weighted RepoSqrt ArgsOnly-LSE0(8.0)`): `s42 = 1.39596, s137 = 1.47455` (`mean = 1.43525`, **`-0.02665`** vs `A1`, `2/2` seeds)
- `A5` (`+ DenseVE-b3_9`): `s42 = 1.37261, s137 = 1.45754` (`mean = 1.41508`, **`-0.02018`** vs `A4a`, `2/2` seeds)
- `A8` (`+ CanonHydraSrc0`): `s42 = 1.27419, s137 = 1.41812` (`mean = 1.34615`, **`-0.08910`** vs `A4a`, `2/2` seeds)
- `A10` (`HydraSrc0 + DenseVE-b3_9 + Data-v2.6 + RepoSqrt`): `s42 = 1.30937, s137 = 1.38624` (`mean = 1.34780`, **`-0.25862`** vs `A0`, `2/2` seeds)
- `W3` (`Wide-12 + HoloDual + NoReset + A10`): `s137 = 1.34410` (**`-0.04214`** vs `A10 s137`, **`-0.29260`** vs `A0 s137`)

## Compliance & Judge Safety (`N1–N6`)
- Zero pretrained weights, zero external data, zero `/data/dev` access, zero copy/pointer/TTA modules (`budget.json = {"test_time_adaptation": false}`).
- Zero hardcoded repo names, subset names (`a, b1..d2`), tool/field/language literals, prompt strings/offsets, or trajectory counts.
- Force-assigned per-rank/per-PID `TMPDIR`/`TRITON_CACHE_DIR`/`TORCHINDUCTOR_CACHE_DIR` (`N4`), CPU-smoke-exercised `warmup_compiled_helpers()` + collective-free HBM preflight (`N1`), `--data` `<root>/train` resolution (`N3`), and `python3 -I` `spec_from_file_location` standalone scorer import (`N6`).
