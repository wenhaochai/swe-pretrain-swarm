# Group C Main Line v2 (`130M`) Merge + LOO Kit (`sr-65`)

Generates preflight-verified, seed-split (`seed 0` + post-`parse()` `args.seed = 1`) `FRAC = 0.1` merge tarballs, 60-second 8xH100 smoke tarballs (`{"smoke": true, "test_time_adaptation": false}`), and coupled Leave-One-Out (`LOO`) interaction ablation tarballs from `/opt/start/mainline/v1_130m/` (`0.152205` 2-seed baseline, acceptance bar `< 0.151205`).

## Supported Components (`make_merge_tarballs.py --components ...`)

### 1. Quality & Knockout Candidates (Flag-Controlled in `base/`)
- `O_EmbSliceAdamH` (`#3961812`): `--emb_slice_adamh 1 --emb_slice_row_eq 0.015` (`emb_wd = 0.0` + 4-slice foliar sphere `AdamH` + 4-slice spherical `O1`/`O1b` export)
- `D5` (`#fa45473`, `seed 0 = 0.150518`): `--crop_warm_div 8 --crop_warm_args_only 1`
- `D5b` (`#6465da3`): `--crop_warm_div 12 --crop_warm_args_only 0`
- `O1` (`#99a2ea7`): `--avg_kind swa_sph05 --swa_every 6 --swa_start 0.80`
- `O1b` (`#0564b38`): `--avg_kind ema_slow_sph075 --ema_every 4 --ema_start 0.78 --power_ema_gamma 2.50`
- `O2` (`#6f978c2`): `--o2_late_cal 1` (cosine `[0.65, 0.90]` to `0.06 / 0.05 / 0.08`, bit-exact to `sr-42/v2-130m-o2-s0@0755c9e3e`)
- `O4_lr072` (`#66884b2`): `--lr_mult 0.72`
- `O5_1msqrt` (`#8b2450b`): `--wsd_shape 1msqrt` (`decay_u = sqrt(cd_prog)`, bit-exact to `sr-40/wip@618c7f2bb`)
- `wsd_decay045` (`#5883313`): `--wsd_decay 0.45`
- `K1_mtp_off` (`#10a8130`, `seed 1 = 0.151443`): `--use_mtp 0`
- `K2_conj_off` (`#7df5be3`): `--beta_conj_peak 0.0`
- `K3_dualsurf_off` (`#4b2e434`): `--use_dual_surface 0`
- `K4a_smear_off` (`#b88a3ff`): `--use_smear 0`
- `K4b_subscale_off` (`#ccc4ff4`): `--sublayer_scale 0`
- `K4c_stride6` (`#92130b5`): `--attn_res_stride 6`
- `K5_headdrop_off` (`#7c8bc3b`): `--head_drop_peak 0.0`
- `K6_flat_ce` (`#0258feb`): `--flat_ce 1`
- `snake_qfix` (`#f11bb0c`): `--snake_qfix 1` (`ISO_SNAKE_QFIX_PAT`, bit-exact to `sr-35/v2-130m-snake-qfix@55936d54ecc3`)
- `smem_49k` (`#a8580bc`): `--smem_49k 1` (`target_vocab = 49,152 = 24 * 2048` + `2048` small-corpus alignment, bit-exact to `sr-35/v2-130m-smem-49k@7226ebb30c44`)
- `lex_idcore` (`#265e367`): `--lex_idcore 1` (`_TRIM_PUNCT` identifier-core `DualSurface` owners, bit-exact to `sr-48/v2-130m-lex-idcore@998dfeac1`)

### 2. Pairwise File-Disjoint Group D Exact-Math Speedups (`opt_kernels/`)
- `G1` (`#b7c094e`, `1.59x` on `130M`, `319.2 -> 200.6 ms/step`): `inkling_attn_fused.py` + `sr72_attn_gl.py` + `sr72_attn_gl2.py`
- `G2` (`#50f2bd4`, **ACCEPTED** on `#d915651` `#3`, `-5.3 ms/step`): `model.py` + `inkling_static_sconv.py` (with `.is_inference()` guard on `_get_head_weight`)
- `G3` (`#e96fd91`, `2.12x` faster `data_prep.py`, `92.8s` vs `196.7s`): `data_prep.py` (merged with `D5` + `snake_qfix` + `smem_49k` across both CPU and DDP paths)
- `G4` (`#78c22bd`, `-6.93 ms/step` SM90 `dyn_sconv`): `inkling_sconv.py`
- `G6` (`#8ed9bfb`, flat-slab ZeRO-1 + SM90 Triton pack/unpack): `optim_zero1.py` (merged with `O_EmbSliceAdamH` + 4-slice `O1`/`O1b`)
