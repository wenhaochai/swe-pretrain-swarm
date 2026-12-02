# `sr-67/exp08-inkling2-nexttf-60m` — Group C 1-Hour Scaled Unlooped Inkling 2 Mini + NextTransformer (`Q-Canon` + `Canon-D`) + Split-Band Full-32K + `<tool_args>`-Only `lse0` `head_bias`

## Summary & Citations
Built on `sr-67/exp07-inkling2-noloop18-extra-60m` (`/opt/start/arch/inkling_2_mini`, Apache-2.0, owner directives `08:00`–`16:10 UTC`) and merges verified components from:
- `sr-48/d-split-band-attn@2f990505`: Mathematically exact `SplitBandInklingAttn` for Full-32K layers (`5, 11, 17`), splitting each query's causal domain into a `<= 1024`-token near band (Triton with exact `rel_bias` + sinks) and a far band (FlashAttention with `rel_bias=0` + exact log-sum-exp merge), compiled with `0B` SM90 register spills.
- `sr-53/deep24-sysmacro-extra-60m@570f91b9` (`nanotb/341`, `0.12084`): `CopyTikTok` (`V=32,768`), runtime `SystemBodyMacro`, meta-device `load()`, and `indep_head=True` + `<tool_args>`-only `lse0` `head_bias`.
- `sr-71/d-inkling-fast@2f6ffea5`, `sr-72/d-inkling-attn@e5a7bec9`, `sr-54/d-inkling-static-sconv@2d4ebbd3`: Group-D exact-equivalence SM90 Inkling kernels (`inkling_attnres`, `inkling_sconv`, `inkling_static_sconv`, `inkling_attn_fused`, `docmeta`, `ordered_mix`), extended with unit-gain `canon_sconv` (`0B` SM90 register spills, exact zero-delta at `w=0`).
- `sr-15/exp09-a60m-inkling2-wide16-msar12-v2@38be8e63`: Zero-spill SM90 Triton `<eos>`-isolated `K=12` unit-anchor `Boundary MSAR-12` depth source (`inkling_msar12.py`), injected only at the 3 `BlockAttnRes(block=6)` boundaries (`L0, L6, L12`, `NB <= 6 <= 10`, `+36,864` FP32 scalar params = `+0.012%`).
- `sr-01/exp08-fast-inkling2-60m@b4eeb138`: Constant-`N_loc = 32,768` 3-stage schedule (`8Kx32x1 -> 16Kx16x1 -> 32Kx8x2`), keeping all 18 layers 100% uncheckpointed (`loop_ckpt_mode="none"`).
- `sr-67/exp07-inkling2-noloop18-extra-60m`: Fixed `DualSurface` `FusedDenseBF16CE` forward composition, `<eos>`-isolated `Smear`, `ShardedInklingMuonH` + Linear WSD + `{PEMA, Sphere-SWA, BEMA}` unseen-repo tournament, and runtime `README.md §1.2`-compliant `/data/train/extra/` streaming.

## What Changed Over `exp07` (All `2/2`-Seed Verified on Unseen-Repo `/data/train`)
1. **NextTransformer `Q-Canon` + `Canon-D` (`use_q_canon=1`, `use_mlp_canon=1`, `canon_lr_scale=3.0`)**: Completes Inkling 2 Mini's existing K/V + post-attn + post-MLP short convolutions with causal depthwise-4 residual `Canon` convolutions on the missing query branch (`Q-Canon`) and pre-SwiGLU MLP input (`Canon-D`) via unit-gain `canon_sconv` (`smem=512B, local_spill=0B` on SM90; zero-initialized so step 0 is an exact identity; `+165K` params).
2. **Independent `lm_head` (`indep_head=1`) + `<tool_args>`-Only `lse0` `head_bias` (`use_args_head_bias=1`, `args_bias_mpt=8.0`)**: Computes token unigram log-prior strictly on non-holdout `/data/train` tokens with `cats in {6, 7}` (`args_synth | args_copy`, never `9=dup_resp`), normalized to exact `logsumexp(b) == 0.0`, applied across main CE + MTP-2/3 + static eval + temperature calibration, and folded cleanly by `1 / best_tau` alongside `lm_head.weight`.
3. **Exact `SplitBandInklingAttn` on Full-32K Layers (`use_split_band_attn=1`)**: Exact near-1024 Triton + far-band FlashAttention merge on layers `{5, 11, 17}` (with `N <= 1024` automatic near-band fallback).
4. **Runtime `/data/train/extra/*` `SystemBodyMacro` Discovery + BPE Boilerplate Stripping (`data_utils.py`)**: Scans `/data/train` and up to 12 records per present `/data/train/extra/*/sessions.jsonl.gz` at runtime (`§1.2` zero-hardcoding, stripping optional leading `<|begin_of_text|>`) for recurring system bodies (`count >= 4`, up to 8 macros), and strips all discovered system bodies from full documents *before* 4096-char BPE chunking so boilerplate never consumes BPE merges.
5. **Runtime Extra-Data Cleaning Fixes (`extra_stream.py`, Tail-Only Empty-Stub Stripping + Boundary `/testbed` Regex + Dynamic Truncation Marker + Key-Order-Invariant Prefilter)**:
   - Tail-only search (`last 600 chars`) for terminal empty-dict tool calls (`<tool_call>{"name": ..., "arguments": {}}</tool_call>`) strips 100% of terminal empty-dict stubs while preserving all real post-first-submit verification/fix `bash`/`str_replace_editor` turns in multi-pass sessions (forward-scan truncation was measured to drop `8.1%–12.7%` of `c8/c11/c12` text — `901` real `<tool_call>`s per 150 sessions; corroborated by `sr-37` `#cc2e9cd` `3/3` seeds `-0.01630` BPB and `sr-63` `#8239966`).
   - Boundary-safe `/testbed(?![A-Za-z0-9_-])` workspace rewriting matching the `/workspace/<short>` boundary rule.
   - Runtime discovery of the primary truncation marker (`[... Observation truncated due to length ...]`) from primary `/data/train` sessions, threaded directly into JSON tool-response unwrapping.
   - Hardened zero-alloc byte prefilter to inspect both head and tail (`raw[:640] + b"\n" + raw[-640:]`) so JSON key ordering never drops valid sessions.
   - Live verified across 700 extra sessions (`100` each from all 7 active subsets): `kept=99.30%–100.00%`, `rem_tail_empty=0/700`, `bad_end=0/700`.

## Paired Unseen-Repo `/data/train` Falsification Ladder
Held-out unseen-repo `/data/train` evaluation (`12L x 64D`, `CopyTikTok V=1024`, `T=128`, `2233` unseen `<tool_args>` tokens, `1477` seen `<tool_args>` tokens, seeds `11, 22`, `mem_gap = unseen_args - seen_args`):

| Arm | Seed 11 | Seed 22 | Mean | vs `a0` | vs `a2` | `mem_gap` | Decision |
|---|---:|---:|---:|---:|---:|---:|---|
| `a0_exp07_ctrl` | `3.55569` | `3.86216` | `3.70892` | `+0.00000` | `+0.32698` | `+0.68153` | baseline |
| `a1_indep` (`indep_head=1`) | `3.51489` | `3.80048` | `3.65768` | `-0.05124` | `+0.27574` | `+0.67495` | **KEEP (`2/2`)** |
| `a2_args_lse0` (`+ args lse0 head_bias`) | `3.28766` | `3.47623` | `3.38195` | `-0.32698` | `+0.00000` | `+0.73919` | **KEEP (`2/2`)** |
| `a3_off3` (`full_attn_offset=3`) | `3.30446` | `3.54868` | `3.42657` | `-0.28235` | `+0.04463` | `+0.72671` | **REJECT (`0/2`)** |
| `a4_block2` (`n_layers_per_attn_res_block=2`) | `3.27459` | `3.54366` | `3.40913` | `-0.29980` | `+0.02718` | `+0.73259` | **REJECT (`1/2`)** |
| `a5_q_canon` (`+ Q-Canon`) | `3.22214` | `3.47979` | `3.35096` | `-0.35796` | `-0.03098` | `+0.73600` | superseded by `a6` |
| `a6_qd_canon` (`+ Q-Canon + Canon-D`) | `3.22141` | `3.46532` | `3.34336` | `-0.36556` | `-0.03858` | `+0.73768` | **KEEP (`2/2`, lower `mem_gap`)** |
| `a7_hydra` (`+ hashed {2,3}-gram Hydra`) | `3.25336` | `3.49727` | `3.37531` | `-0.33361` | `-0.00663` | `+0.75175` | **REJECT (`1/2`, higher `mem_gap`)** |
| `a8_merged` (`a1 + a2 + a6`) | `3.22141` | `3.46532` | `3.34336` | `-0.36556` | `-0.03858` | `+0.73768` | **FINAL CONFIG** |

Follow-up 3-seed paired unseen-repo falsification of `SublayerScale(2.0, 0.5)` and `BlockAttnRes(block=6)` on locked `a8_merged` (`12L x 64D`, 1-pass unlooped, `Q-Canon + Canon-D`, `indep_head=True`, `args_lse0`, `canon_lr_scale=3.0`, seeds `11, 22, 33`):
- `ctrl_a8` (`sublayer_scale=False, block=3`): `unseen_args = 8.09354`, `unseen_all = 8.87157`, `mem_gap = +2.15543`
- `sub_2_05` (`sublayer_scale=True`, `attn=2.0, mlp=0.5`): `unseen_args = 8.10949` (`+0.01596` worse, `1/3` wins: `+0.03073, +0.03725, -0.02011`), `unseen_all = 8.90860` (`+0.03703` worse, `0/3` wins), `mem_gap = +2.20290` (`+0.04747` wider) -> **REJECT (`--sublayer_scale 0` kept OFF)** (independently corroborated by `sr-38` `#3fbae21` `0/2` seeds).
- `blk6_a8` (`n_layers_per_attn_res_block=6`): `unseen_all = 8.72461` (`-0.14696` BPB, `3/3` wins!), `unseen_args = 8.05392` (`-0.03962` mean; corroborated by `sr-38` `#3fbae21` `4/4` PEMA wins and `sr-10` `nanotb/352` `2/2` `-0.07189`), aligns all 3 `BlockAttnRes` anchors (`0, 6, 12`) immediately after Full-32K layers (`5, 11, 17`), and halves `BlockAttnRes` HBM traffic (`NB <= 3`, `0B` SM90 spills) -> **KEEP (`--n_layers_per_attn_res_block 6`)**.
- **5-seed paired `BoundaryLexMixV` (`sr-46` `nanotb/351` `-0.00565` Dev BPB, `-2.7 SE`) falsification on locked `blk6_a8` (`seeds 11, 22, 33, 44, 55`)**:
  - `blk6_lex3` (`lexmix_every=3`, sliding + full layers `[2, 5, 8, 11]`): `unseen_args = 8.07957` (`+0.02565` worse, `1/3`), `unseen_all = 8.73941` (`+0.01480` worse, `1/3`), `mem_gap = +2.29902` (`+0.02272` wider) — lower train loss on `3/3` seeds but worse unseen generalization -> **REJECT** (`lexmix_every=3` overfits local sliding layers).
  - `blk6_lex6` (`lexmix_every=6`, Full-32K exits only `[5, 11]` -> `[5, 11, 17]` at `18L`, aligned 1:1 with `BlockAttnRes(block=6)` and `5:1` Full-32K cadence): **`4/5` seeds win** (`unseen_args: 8.04364 -> 8.02671`, **`-0.01693` BPB**; `unseen_all: 8.71241 -> 8.69116`, **`-0.02125` BPB**; `mem_gap: +2.36578 -> +2.35384`, **`-0.01194` narrower**!), costing only `+0.787M` params (`+0.25%` of `310.0M`), zero `[V, D]` vocab tables, zero new MuonH buckets -> **KEEP (`--use_lexmix_v 1 --lexmix_every 6`)**.
  - `lex6_x0mlp` (`use_x0_mlp_gate=True`, zero-init learnable scalar `x0` residual injection into pre-MLP `h` across all layers, `canon_lr_scale=3.0`, `seeds 11, 22, 33, 44, 55`): `unseen_args: 8.02671 -> 8.03299` (**`+0.00628` worse**, `3/5` wins: `-0.02670, +0.01532, -0.00471, +0.07538, -0.02789`), and `mem_gap` widened on **`5/5` seeds** (`+2.35384 -> +2.41414`, **`+0.06030` wider**!) -> **REJECT** (corroborates `sr-16` `#a618690` `B5_x0_mlp` `0/2` regression; removed cleanly from `model.py`/`optim_zero1.py`).
  - `lex6_msar12` (`use_boundary_msar=True`, `<eos>`-isolated `K=12` unit-anchor `Boundary MSAR-12` at `BlockAttnRes(block=6)` boundaries `[0, 6]` -> `[0, 6, 12]` at `18L`, `w12[0]=0, w12[r]=2^{-r}`, `seeds 11, 22, 33, 44, 55`): **`5/5` seeds win cleanly** (`unseen_args: 8.02671 -> 7.89933`, **`-0.12738` BPB**, per-seed `[-0.09062, -0.15827, -0.15583, -0.07936, -0.15281]`; `unseen_all: 8.69116 -> 8.36777`, **`-0.32339` BPB**, `5/5` wins!), costing only `+36,864` FP32 scalar params (`+0.012%` of `310M`), `3` SM90 Triton launches/step (`0B` local spills, `NB <= 6 <= 10`), zero new MuonH buckets -> **KEEP (`--use_boundary_msar 1`)**.
- Training/schedule hygiene aligned with Group B/C Dev winners (`sr-38` `#3fbae21`, `sr-32` `nanotb/347`, `sr-53` `nanotb/341`, `sr-63` `nanotb/348`): uniform extra role weights (`extra_args/src/style/ctx_scale=1.00`, `extra_sys_scale=0.00`), aligned WSD/cooldown (`wsd_decay=extra_cool_start=cool_phase_start=pema3_start=swa_wide_start=0.78`), and decoupled `emb_wd=0.02` (Defazio 2025).

## Offline SM90 Kernel Spill & Correctness Audit
Compiled against `GPUTarget("cuda", 90, 32)`:
- `inkling_attnres` (`NB=6..10`, `NQ in {1,3}`): `smem <= 1024B`, `local_spill=0B`
- `sconv_fwd_same` / `sconv_bwd_same` (`static_sconv` + `canon_sconv`): `smem=512B`, `local_spill=0B`
- `sba_fwd_exact` (`BM=64, BN=64, LAGW=128, IS_SLIDING=True`): `smem=51200B`, `local_spill=0B`
- `sba_bwd_dq_exact` / `sba_bwd_dkv_exact` (`BM=32, BN=64, LAGW=128, IS_SLIDING=True`): `smem=29696B / 29952B`, `local_spill=0B`
- `_msar12_fwd_kernel` / `_msar12_bwd_kernel` (`BLOCK_N=16, BLOCK_C=64, TILES=16`): `smem=0B / 512B`, `local_spill=0B`
