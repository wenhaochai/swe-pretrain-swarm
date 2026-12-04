# `v1_130m`: Frozen Main Line v1 (130M) Baseline Submission

Standard `nanotb.judge --mode speedrun` submission implementing the frozen **Main Line v1** 130M recipe with a single dataset-fraction knob `FRAC` (`train.py`, default `FRAC = 0.1`).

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

## Single-Factor Ablation O2 (`sr-42`, `#6f978c2`)
- **Base**: `/opt/start/mainline/v1_130m/` (`12/13` `.py` files + `budget.json` 100% SHA-256 identical).
- **Single factor (`O2` in `CANDIDATES.md`)**: Late auxiliary loss calibration (`train.py` only):
  - Preserve 100% stock early supervision over `t_frac in [0.00, 0.65]` (`af = af_dead = af_src = 1.0`, `w_copy_src = 0.42`, `stage1_end = 0.12`, `stage2_end = 0.65`, `p_cal` over `[0.65, 0.85]`, `head_drop` until `0.82` all unchanged).
  - Smooth cosine cooldown over `t_frac in [0.65, 0.90]` to calibrated `[0.05, 0.10]` floors (`anneal_min_dead = 0.05`, `anneal_min = 0.06`, `anneal_min_src = 0.08`, removing `max(0.50, anneal_min)` clamp) and hold stationary over `t_frac in [0.90, 1.00]`.
  - Zero token, step-count, or step-time change (`12,034` steps on `seed 0`, `11,987` steps on `seed 1`).
- **This directory**: `seed 1`.
