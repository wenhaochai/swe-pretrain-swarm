# `[B][60m]` `sr-27/exp16-b60m-inkling2-wide12-fourier-canond-hydra`: Unlooped `Wide-12L x 1280D x 3840I` `Inkling 2 Mini` (`loop_num_passes=1`, `DCT-FA3`, `SWA-512`, Zero-VRAM Fused `Canon-D SwiGLU`, `MLP-x0`, `Hydra-Source0` + `B-LexMixV`) + `DualSurface` + Stage-2/2.5 Curated `extra/` + `R1Safe` `WSD(0.78)` Cooldown

## Overview & Post-Mortem of `job 9` (`nanotb/460`, `0.149920`)
`job 9` (`exp15`, `nanotb/460`) validated our first `Inkling 2 Mini` port cleanly (`ok=True`, `10/10` zero-crash record, `5,363` steps in `3,550.60 s`, `causal_check=True`, `stateless_check=True`), landing at `dev_bpb_tool_args = 0.149920`. Post-mortem isolated three orthogonal bottlenecks in `exp15`:
1. **Trunk throughput & width**: `exp15` ran `16L x 1024D x 3072I` (`W=1024`, exact RelLag) at ~`640 ms/step`, whereas `Wide-12L x 1280D x 3840I` (`20Q/5KV`) + `DCT-FA3(near=64, freqs=16)` + `SWA-512` + fused `canond_swiglu_packed` delivers higher per-token representation capacity at ~`1.5x` higher step throughput (`0` extra saved activations for `Canon-D`).
2. **Lexical synthesis & surface sharing**: `exp15` disabled `DualSurface` (`use_surface_emb=0, use_surf_head=0, head_row_eq=0.0, wd_emb=0.0, word_drop=0.0`) and stripped system bodies before BPE (`sys_macro_strip_bpe=1`), starving rare unseen-repo identifier subwords at `V=32,768`.
3. **Stage-2 `extra/` starvation**: `exp15` mounted `2.2 B` curated `extra/` tokens at `extra_curated=2` yet set `extra_s2_f_base=1.0`, exposing `extra/` only in the short `[0.54, 0.78]` bridge (`28%`).

`exp16` resolves all three simultaneously while keeping strict compliance with all campaign directives (`arch=inkling2`, `loop_num_passes=1`, `air_decay=0`, linear `WSD` `wsd_decay=0.78`, norm-preserving `MuonH` `fball_final_scale=1.0`, `budget.json = {"test_time_adaptation": false}`, `target_train_wall=3465.0s <= 3,600s`).

## Controlled 2-Seed Unseen-Repo `resolved==1` `<tool_args>` BPB Ablations (`seeds 1337, 2027`, Lossless Zero-UNK BPE)
| Arm | Unseen-Repo `<tool_args>` BPB (`s1337 / s2027`) | Mean `<tool_args>` BPB | Delta | Verdict |
|---|---:|---:|---:|---|
| `C1_base` (`Inkling2Mini` `1-pass` control) | `1.6555 / 1.6742` | `1.6648` | `0.0000` | Baseline |
| `C3_canond` (`+ 4-tap <eos>-isolated Canon-D` before SwiGLU, `lr_scale=3.0`) | `1.6484 / 1.6744` | `1.6614` | `-0.0034` | **KEEP** (fused via zero-extra-VRAM `canond_swiglu_packed`) |
| `C4a_x0_post_s08` (`+ post_ln scalar mlp_x0_anchor=0.08`) | `1.6414 / 1.6658` | `1.6536` | **`-0.0078` vs `C3`** | **KEEP (`2/2` seeds; beat `C4b_pre=1.6573`)** |
| `C5a_hydra_src0` (`+ HydraLexicalMemory(source0, scales=2,12,3,13, proj_zero=1)`) | `1.6382 / 1.6520` | `1.6451` | **`-0.0085` vs `C4a`** | **KEEP (`2/2` seeds)** |
| `C5c_hydra_blex` (`+ B-LexMixV` value residual from `x0`) | `1.6414 / 1.6454` | **`1.6434`** | **`-0.0102` vs `C4a`** | **KEEP (`2/2` seeds + `0%` `world=8` ZeRO-1 padding at `blex_v_every=3`)** |
| `C6_deep_eqst` vs `C7_wide_isoh100` (`Wide x 1.25D` at iso-H100 wallclock) | `1.5918 / 1.5880` (`C7`) | **`1.5899`** | **`-0.0898` vs `C6` (`1.6797`)** | **KEEP `Wide-12L x 1280D x 3840I` (`2/2` seeds)** |

## Architecture, Kernel & Data Stack (`Wide-12L x 1280D x 3840I`, `world=8`)
1. **Zero-Extra-VRAM Fused `canond_swiglu_packed` (`inkling_canond_swiglu.py`)**:
   - Custom Triton `torch.library.custom_op` fusing `<eos>`-isolated 4-tap depthwise `Canon-D` conv (`gu_sconv_w`) + softcapped SwiGLU (`gate_cap=4.0, up_cap=25.0`), recomputing the 4-tap conv from `gu_raw` in backward (`0.00 GiB` extra saved activations, `0` `torch.compile` graph breaks, `TRITON_INTERPRET=1` verified to `6.68e-6` FP32 / `3.12e-7` BF16 `dw_rel`, collective `dist.all_reduce(MIN)` CUDA startup `self_check` fallback).
2. **Trunk & Routing (`model.py`, `inkling_attnres_v2.py`, `inkling_fourier_attn.py`)**:
   - `12L x 1280D x 3840I`, `20Q / 5KV` (`head_dim=64, d_rel=16`), `SWA-512` (`rel_extent=512`) + `Full-32K` at `L5, L11` (`full_attn_every=6`, `n_layers_per_attn_res_block=6`), `DCT-FA3` (`near=64, freqs=16`), `post_ln` scalar `mlp_x0_anchor=0.08`, `HydraLexicalMemory(source0, scales=[2,12,3,13])` as persistent `BlockAttnRes` source `0`, and `B-LexMixV` on `L2, L5, L8, L11` (`blex_v_every=3`, giving `12+12+12+4 = 40` `(320, 1280)` matrices = **`0%` `world=8` ZeRO-1 padding** on the KV/rel/blex & gate/up `MuonH` buckets, `354.46M` total / `270.58M` non-embedding params).
3. **Lexical Surface Sharing & 4-Stage Curated `extra/` Curriculum (`train.py`, `extra_curated.py`, `optim_zero1.py`)**:
   - `DualSurface` (`use_surface_emb=1, use_surf_head=1, head_row_eq=0.15, wd_emb=0.015, word_drop=0.015, drop_head=0.015`, folded into `embed`/`lm_head` before save for `0.0` scoring overhead) + `SqrtRepo-ArgsLSE0` `head_bias` + `sys_macro_strip_bpe=0`.
   - `Stage 1 [0.00, 0.18]` (`16K x 16`, primary `R1Safe`) -> `Stage 2 [0.18, 0.58]` (`32K x 8`, `48%` primary / `52%` curated `extra/` `0.48/0.34/0.18`) -> `Stage 2.5 [0.58, 0.78]` (`32K x 8`, `78%` primary / `22%` curated `extra/` `0.78/0.16/0.06`) -> `Stage 3 [0.78, 1.00]` (`32K x 8`, `100%` primary `R1Safe` linear `WSD(0.78)` cooldown + re-origined `PEMA(0.79)`/`SWA` selection).
