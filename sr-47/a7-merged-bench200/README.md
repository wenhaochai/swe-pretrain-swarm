# `v1_130m` + G1 (`sr-72`/`sr-53`) + Area A7 Unified 3-Way Merge (Gen-14: `sr-47` + `sr-48` + `sr-25`)

Unified exact-math **Area A7** production submission combining:
- **Part 1 (`sr-47`, `cuda_kernels.py`)**: 4-way zero-spill SM90 `FusedDenseBF16CE` (`smem256`, `86.2%` HBM peak) + `FusedBatchedMTPDenseBF16CE` + `unit_grad_out=True` + zero-sync `read_step_stats()`.
- **Part 2 (`sr-48`, `lexical.py`)**: SM90 Gen-4 DualSurface forward/backward (`ROWS_PER_CTA=8` multi-row tiling, LPT Wave-0 + `MLP=4` heavy/light-split CSR `scatter_surface_grad_`, wide-512 `MLP=4` sorted `embed` backward) + `begin_step_embed_grad`/`finish_step_embed_grad` + `fold_surface_rows_`.
- **Part 3 (`sr-25`, `mtp_kernels.py`)**: Gen-2 `37`-kernel zero-spill SM90a MTP suite (`FusedDualMTPHorizonOp` `horizon_heads_dual_forward`, mixed `(h: bf16, e: fp32)` kernels, 1-launch `doc_boundaries_all_micro_kernel` + `defer_doc_sync=True` + `resolve_doc_slices`, `MTPForkGather`, and post-65% `if mtp_active:` zero-memset skip), plus `noexec` FUSE `TMPDIR` JIT hardening and `_rank0_checked` DDP collective guards.
- **Attention base**: `gd_g1` (`sr-72` Gluon `hd=64` + `sr-53` `hd=128` `w8` auto-selected when `head_dim == 128`).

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
