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

## 8xH100 Smoke Result (`Job 14`, `sha256: 6ed618644b5ffe4fce0a94710664f4d7cf1c295bd77318114586aa98a2d71947`)
- **`ok = True`**, `roundtrip = True`, `offsets = True`, `causal = True`, `stateless = True`, `dev_access = []`
- **`step_seconds_median = 0.314585` (`314.59 ms/step`)** vs `321.52 ms/step` stock (`Job 12`) = **`-6.93 ms/step`** (`-5.01 ms/step` vs `319.6 ms/step` host baseline; `190` steps vs `187` in `60.26s`), `mem_gb = 18.38 GiB`
- `seed=0` loss parity vs `Job 12` stock `gd_joint_opt`:
  - `step 1`: `10.395555` vs `10.395555` (`|dLoss_1| = 0.000000 <= 1e-4`)
  - `step 2`: `12.389207` vs `12.389098` (`|dLoss_2| = 1.09e-4`)
  - `step 3`: `10.829421` vs `10.829241` (`|dLoss_3| = 1.80e-4`)
  - `step 50`: `6.279685` vs `6.279415` (`|dLoss_50| = 2.70e-4`)
  - `step 100`: `4.653688` vs `4.654314` (`|dLoss_100| = 6.26e-4`)
  - `step 150`: `3.697736` vs `3.645572` (`|dLoss_150| = 0.0522 <= 0.14`)
