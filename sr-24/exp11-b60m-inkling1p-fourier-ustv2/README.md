# `exp11` (`[B][60m]`, `sr-24`): 1-Pass `Inkling 2 Mini` (`18L x 1024D`) + `Fourier-RelLag` + `UST-v2` Extra + Frozen `lse0` `<tool_args>` Head-Bias

## Overview
From-scratch, pure-static (`budget.json = {"test_time_adaptation": false}`) 1-hour `[B][60m]` speedrun submission on the **1-pass `Inkling 2 Mini` trunk (`loop_num_passes = 1`, `18L x 1024D`, `inter = 3072`, `5:1` W=1024 : Full-32K at `L5, L11, L17`, `DenseVE-b3` + `XSA-full`)** combining:

1. **SM90 `Fourier-RelLag` Attention (`inkling_attn_fourier.py`) + Constant `262,144` tok/step (`--stage3_double 0`, `N_loc = 32,768`)**:
   - Exact `Near-64` causal relative-lag Triton kernel for `0 <= lag < 64` + analytical DCT-II Carrier (`K = 32`, `hd = 128`) dispatched directly to SM90 FlashAttention-3 (`varlen`) for `64 <= lag <= 1024`, combined via exact online log-sum-exp (`lse`) with zero score-matrix materialization.
   - Single-sync per-step `precompute_fourier_step_meta` (`item()` syncs/step: `19 -> 1`) + `sr-54@4fa0dae8` reverse-tap `inkling_static_sconv.py` + `sr-71` `inkling_sconv.py` + zero-copy `out.squeeze(0)` `inkling_attnres.py` + `sr-66@8bf13362` CUDA BF16 `Linear` precast (excluding FP32 `rel_proj` and `lm_head`).
   - Constant `262,144` tok/step across all 3 progressive sequence stages (`8K -> 16K -> 32K`, `N_loc = 32,768`, `loop_ckpt_mode = "none"`), preserving ~30% more `ShardedInklingMuonH` steps at `32K` (`nanotb/381` vs `nanotb/387`).
2. **Group B Zero-Hardcoding Data Efficiency, Anti-Memorization & Output Calibration**:
   - **Frozen `<tool_args>` `fixed_lse0` Logit Prior (`--head_bias_mode fixed_lse0`, `alpha = 0.5`, `mass = 2.0`, `args_w = 0.85`)**: Zero-mean centered `lse0` empirical unigram log-prior (`0.85 * p_args + 0.15 * p_all`) fit strictly on non-holdout `/data/train` tokens at setup and registered as a persistent buffer (`head_bias`) inside `Inkling2Mini`. Validated across `7/7` seeds (`2/2` primary-only unseen-repo seeds `-0.01444` BPB + `2/2` active-extra unseen-repo seeds `3.09991 -> 3.09120` on both `synth_bpb` and `copy_bpb` + `sr-67` `5/5` seeds).
   - **Runtime `UST-v2` `/data/train/extra` Curation (`extra_stream.py`, `README.md §1.2` & `§1.3` compliant)**:
     - Runtime byte-trigram hashed DSIR log-odds subset importance weighting (`--extra_dsir_weight 1`) + modal-turn pacing against primary resolved sessions.
     - Per-task CRC32 deduplication (`--extra_task_dedup_cap 2`) + zero-overlap holdout prompt/repo CRC filtering.
     - Pathological repetitive-tail truncation (`--extra_antiloop_trunc 1`: truncating >3x repeated assistant action turns and >64-turn runaways).
     - Schedule-aligned extra curriculum (`--extra_mid_start 0.54 --extra_cool_start 0.76 --extra_cool_p_a 0.05`), providing a clean 2% async queue flush before `0.78` WSD cooldown.
   - **Schedule-Aligned `0.78` Multi-Horizon `Sphere-SWA` + EDM2 Power-EMA (`gammas = (6.94, 12.0, 16.97)`) + BEMA + OOS `1/tau*`**:
     - `swa_wide_start = 0.78` aligned with `0.78` Linear WSD decay and primary `cool` phase, evaluated on repo-disjoint `val_sel` (`CAT_ARGS` byte-weighted BPB) with `DualSurface` fold-in and 1-DOF `1/tau*` temperature fold into `lm_head`.

## Compliance & Judge Safety
- Zero pretrained weights, zero external data, zero `/data/dev` access, zero copy/pointer/TTA modules (`budget.json = {"test_time_adaptation": false}`).
- Zero hardcoded repo names, subset names (`a, b1..d2`), tool/field/language literals, prompt strings/offsets, or trajectory counts.
- Supports both `nanotb.judge.data_view` (`--data <out>/data` with `train/` and `tokenizer/` symlinks) and direct split directories (`--data /data/train`), standalone `python3 -I` `spec_from_file_location` import of `model.py`, and collective-safe 8-rank DDP teardown.
