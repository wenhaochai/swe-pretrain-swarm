# `a9_phase2_prod`: Unified Area A9 (`Part A v4 + Part B v7.3 + Part C v3.1`) Phase-2 Drop-In

Standard `nanotb.judge --mode speedrun` Phase-2 ladder drop-in (`130M`, `300M`, `520M`, `1.2B`) combining:
- **`Part A v4` (`sr-54`, `sr54_comm_rs.py`)**: Reverse-layer bucketed FP32 `reduce_scatter_tensor` overlapped with `tot_m.backward()`, LPT bucket-balanced `8/8`-rank ZeRO-1 ownership (`5.07x -> 1.03x` RS bytes at `1.2B`, `0.0`-ULP Stock `rank_state_dict` bijection), single-layer `L0` tail bucket, and SM90 `64x64` `v4.b32` + `L1::evict_first` pack.
- **`Part B v7.3` (`sr-27`, `sr27_comm_ag.py`)**: Earliest-Deadline-First `Head-Last` / `Head-First` `lm_head` overlap, shape-adaptive `Largest-First` (`< 384 MiB`) / `Attention-First` (`>= 384 MiB`), pre-`_MLP_POST` wait + split `bucket0_l0`/`bucket0_rest` SM90 `v4.b32` unpack, coalesced `w_act_b2_slab`, `TensorImpl::_version` C++ increment (`_bump_param_versions`), and cross-area `A6` (`sr41_mlp_packed` dict `_a6_mlp_cache` + `_PTR_TO_PACKED`), `A7`, `A8` (`sr52_muon_ns` + `sr26_optim_elem`), `A10` (`sr43_sac_ckpt`), `A11` (`sr63_cuda_graphs`), and `A12` safety.
- **`Part C v3.1` (`sr-36`, `sr36_zero1_adam.py`)**: 8x ZeRO-1 sharded `embed.weight` + `non_2d` AdamW/Adam (`-1.54 GB`/GPU at `1.2B`) on a dedicated `self._adam_stream` parallel to `PolarExpress` (`0` `main_stream` wait), 64B-aligned zero-copy `non_2d` `p.data` slab views (`300 -> 0` `_foreach_copy_`/step) with `_bump_adam_param_versions()`, SM90 Triton 2-group FP64 norm + fused clipped `AdamW`, coalesced `pg_adam` backward RS + AG, and isolated `pg_ctrl` scalar reductions.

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
