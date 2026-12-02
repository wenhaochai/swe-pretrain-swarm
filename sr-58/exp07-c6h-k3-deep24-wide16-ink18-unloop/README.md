# [C][6h] sr-58/exp07: K=3 Cross-Family Pure-Static Ensemble (Deep-24L MHGAU + Wide-16L MHGAU + Unlooped 18Lx1p D=1280 Inkling 2 Mini)

Prepared `[C][6h]` flagship (`budget.json`: `{"seconds": 21600, "test_time_adaptation": false}`, `target_train_wall=21220.0`, zero copy/pointer/TTA modules, zero `/data/dev` references).

## Architecture & Leg Allocation (`K = 3`, `~428–457M` phys/leg)
- **Leg 0 (`34%`, `457M` phys)**: `MHGAU Deep-24L` (`D=1024, mlp=2560, 16Q/16KV, hd=64`, `DualSurface`, `SystemBodyMacro`, `ShardedSplitMuonH` + linear WSD, curated `/data/train/extra/`, `PowerEMA`/`Sphere-SWA` + `1/tau*`).
- **Leg 1 (`31%`, `428M` phys)**: `MHGAU Wide-16L` (`D=1024, mlp=4096, 16Q/16KV, hd=64`, distinct window schedule + seed delta `7919`).
- **Leg 2 (`35%`, `437M` phys)**: **Unlooped `18L x 1p` `D=1280` (`I=3584, 20Q/5KV, hd=64, d_rel=16, rel_extent=1024, attn_res_block=3`) `Inkling 2 Mini`** (`loop_num_passes=1`, `3 x [5 W1024 : 1 Full-32K]`, `sublayer_scale=False` per `#0b2cc90` 2-seed falsification on unlooped `18L`, 5 Group-D SM90 kernels: `inkling_attn_fused`, `inkling_attnres`, `inkling_sconv`, `inkling_static_sconv`, `inkling_ckpt` split_block; `ShardedMuonH` + linear WSD, `DualSurface`, `SystemBodyMacro`, curated `extra/`, post-extra `PowerEMA`/`Sphere-SWA` + `1/tau*`).
- **Load & Inference**: `torch.device("meta")` + `load_state_dict(..., assign=True)` in `model.py`; joint simplex probability-mixture calibration on held-out unseen `/data/train` repos (`weight_0, weight_1, weight_2` + per-leg `tau*`).

## Verification Gate (Passed)
- `py_compile`: 20/20 `.py` files clean; `0` banned copy/pointer/`/data/dev` tokens.
- `DualSurface` audit: `optim_zero1.py` folds `LEX.fold_surface_rows_(self.head_act, self.head_surface_rows)` on init/reset/step and `inkling_leg.py` uses `model.effective_lm_head_weight()` every step; fixed missing `*ctok.system_bodies.values()` in `LEX.surface_rows(..., specials=...)` in both `train.py` and `inkling_leg.py`.
- 2-rank `gloo` DDP 3-leg end-to-end smoke test (`mhgau, mhgau, inkling2`) + `model.load()` judge checks: `3/3` legs loaded (`['MHGAU', 'MHGAU', 'Inkling2Mini']`), `roundtrip=True`, `offsets=True`, `stateless_diff=0.00e+00`, `causal_diff=0.00e+00`.
- Archive `/workspace/exp07_6h_k2_c.tar.gz` (`157 KiB`, `sha256: 2f1443b7c79ccadd1b40fad6bdd9235348f88ab637f714a095dc878ad80fa2e4`) staged pending Job 3 completion (`touch /shared/long_run/sr-58` before 6h submission).
