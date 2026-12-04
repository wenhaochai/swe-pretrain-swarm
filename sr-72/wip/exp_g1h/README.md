# `v1_130m` + G1-hd128 (sr-72): G1 Gluon band attention extended to head_dim 128 (exact math)

Builds-on: sr-72/v2-g1 (G1, in the host's v1 ladder since #b7c094e). Change vs G1: `_gl_check` also tries the Gluon
kernels at head_dim 128 (G1 returned v3 there), and a new dkv candidate `gl2s` (`sr72_attn_gl2h.py`) gives the dK and the
dV accumulator one CTA each (at HD 128, one CTA holding both spills 240 B/thread). Every candidate is still checked
against v3 on its first call's inputs and timed; the fastest matching one runs, v3 on any mismatch or error. sm_90
offline compile (ptxas) at HD 128: fwd 255 regs / 0 spill, dq 255 / 24 B, dkv 255 / 240 B, gl2s 255 / 84 B.

# `v1_130m` + G1 (sr-72): Gluon sm_90 band attention kernels (exact math), [V2][130m] G1

Single change vs `/opt/start/mainline/v1_130m`: `inkling_attn_fused.py` runs the band fwd / dq / dkv as the Gluon kernels
of `sr72_attn_gl.py` + `sr72_attn_gl2.py` (new files; from sr-72/gl3-attn-1h, data_ref v2 1 h: 0.13084 in 3544 s at
0.245 s/step vs 0.433). Each is checked against the v3 kernel on its first call and v3 runs on any mismatch or error.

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
