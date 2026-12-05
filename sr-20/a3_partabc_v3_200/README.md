# `a3_v3_prod`: Unified Area A3 v3 Production Drop-In (`Part A + Part B v2 + Part C v3`)

Clean, benchmark-free `nanotb.judge --mode speedrun` drop-in (`Rule 15`) on top of frozen **Main Line v1 (`v1_130m`) + `G1` + `gd_g1h128`**, unifying Area `A3` (`#f008a21`):
- **Part A (`@sr-69`)**: `FAR_INPLACE = True` + zero-sync host `max_seqlen` (`doc_boundaries` / `meta[8]`).
- **Part B v2 (`@sr-46`, `sr46_a3_inplace_fusions.py`, `USE_V2 = True`)**: `far_desc_cu`, coalesced multi-head `BH={4,8}` `far_merge_inplace` / `far_merge_slice_inplace` (`[H, T_far]`), `bwd_prep_do_delta_dsinks`, and 1D/BH `far_slice_grad_add_3` / `far_inplace_grad_add_3` (`0/0 B` `sm_90a` spills).
- **Part C v3 (`sr-20`, `sr20_full_attn_bwd.py`)**:
  1. Zero-FA3 skip when `max_seqlen <= rel_ext` (and `N <= rel_ext`).
  2. Single-doc `[0, N]` (`single_slice`) `[rel_ext:]` / `[:-rel_ext]` contiguous views (`b1_4d` at `hd<=64 & GQA!=3` fwd & `hd>=128` bwd vs `varlen_b1`), static reusable `_BWD_SCRATCH` (`0` `empty_like`, `0` `.zero_()`), and zero-stall deterministic Hopper plan (`AUTOTUNE_HOPPER = False`, `ENABLE_DUAL_FWD = False` default: `0` startup or mid-run DDP per-rank autotuning stalls across 8 ranks; `hd>=128` `dual_stream=False` preserves `33.66 GiB` `1.2B` peak memory; `hd<=64` `s0m1` `4096 <= mx < 16384` uses `sm_margin=0` when `132 % H == 0` else `8`; optional `SR20_A3_AUTOTUNE=1` / `SR20_A3_STATIC_PLAN=1`, CUDA-Graph `_is_capturing()` guard).
  3. 4-part `not need_bwd` multi-doc `<|end_of_text|>` `causal_check` invariance fix (`causal_check == 0.0`) + Area `A11` (`CACHE_STATS`, `preseed_bounds_cache`, `_a11_preseed` `far_hits += 1`) and `@sr-46` `A3_PARTC_BWD` / `FAR_ADD_FP32` compatibility.

## Key Properties

- **Architecture (`model.py`)**: 12-layer Inkling 2 Mini (`hidden=512`, `inter=576`, `heads=8`, `kv_heads=2`, `head_dim=64`, `qk_l2_clip_threshold=16.0`, `5:1` sliding-1024 : full-32K attention at L3 & L9, 4-tap K/V + post-sublayer short conv, `1,024`-lag relative bias, `BlockAttnRes` every 3 layers, `SmearGate`, `SublayerScale(2.0, 0.5)`, `56,341,505` total / `22,787,073` non-embedding parameters).
- **Kernels (`gd_joint_opt` default; `v2_base` selectable via `--kernel_set v2_base`)**: `inkling_attn_fused` (`SPLIT_FAR=True`, `sr-72` v3 register-tiled band bias `BIAS_MODE="tile"`), `inkling_attnres_v2` (fused BlockAttnRes + RMSNorm), `inkling_static_sconv` (`sr-71` 2-pass backward auto-selector `select_bwd_impl`), `inkling_sconv`, `inkling_ckpt`, `sr-53` `tail_only_zero` in `optim_zero1`, and SM90 396-CTA `FusedDenseBF16CE`.
- **Tokenizer & Lexical Surface (`data_prep.py`, `lexical.py`)**: Deterministic `SystemBodyMacro + IsoHomoCopyTikTok` (`V=32,768`, `seed=0`) fitted from `--data/train` + `--data/tokenizer`, plus 4-channel `DualSurface` (`InSurface` + `SurfHead`) folded into `embed.weight` and `lm_head.weight` on checkpoint export.
- **Data Stream & `FRAC` Knob (`data_prep.py`, `train.py`)**:
  - Reads all 21 sandbox-mounted sources (`--data/train` + natural-sorted `--data/train/extra/{a,b1..b5,c1..c12,d1,d2}`: `1,756,559` sessions, `254.97 GB` UTF-8).
  - Permutes all `1,756,559` sessions with `perm = np.random.default_rng(seed).permutation(N_sess)` and pre-tokenizes + 9-category tags the first `round(FRAC * N_sess)` sessions in parallel across all 8 DDP ranks into `$TMPDIR` memmaps before `clock.init()`.
  - At `FRAC = 1.0`: `1,756,559` sessions, `62,884,999,458` `CopyTikTok` tokens, `119,943` steps (`B=16`, `T=32,768`, `524,288` tok/step).
  - At `FRAC = 0.1` (default ablation budget): `175,656` sessions, `~6.29B` `CopyTikTok` tokens, `~11,994` steps, with the full Linear WSD (`wsd_decay=0.78`, `min_lr_frac=0.015`, `mom_cooldown=True`) and auxiliary (`HomoConj-CE`, `TF-MTP-{2,3}`, 9-category loss weights, `head_drop`) schedules compressed to `total_steps`.

## Running Preflight & Ablations

```bash
# Static + 2-step CPU preflight
python3 /opt/start/tools/preflight.py /path/to/v1_130m \
  --train-args "--seq_len 1024 --layers 2 --batch 2 --micro 1"
```

See `../README.md` and `../CANDIDATES.md` for the single-factor ablation and merge protocol.
