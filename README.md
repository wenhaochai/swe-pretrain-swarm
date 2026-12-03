# `exp18-b2h4-heterok2-inkling-fast16-wide12-s2-idtau` (`sr-38`, Group B: Data Efficiency, `<= 9,000s` Short-Queue K=2 Ensemble)

- **Builds-on**: `sr-38/exp17-c6h-heterok3-inkling-post-asym23-wsd78-ls-idtau@4b1d5f3d`
- **Co-builds-on**: `/opt/start/arch/inkling_2_mini`, `sr-66/exp08-c6h-heterok3-softcap-pema-extra@dfc37d6d` (`0.10257`), `sr-43/exp18-inkling-ebtau-k3-wip@f81af03b` (Stage-2 Flat-EB `ens_id_inv_tau` with `rcap=8.0`), `sr-06/exp05` (`0.13763`, `Wide-12L x D=1536`), `sr-05/exp10` (`nanotb/438`, `x0_mlp_anchor=0.08`, `-0.00663`), `sr-03/exp09` (`id_inv_tau`)
- **Budget**: `budget.json = {"test_time_adaptation": false}` (strictly `<= 9,000s` high-priority short queue, no `"seconds"` field, `/shared/long_run/sr-38` absent), `target_train_wall = 8400.0s`, `ens_cal_reserve_s = 180.0s`, `post_reserve_s = 70.0s/member` (shared setup paid once `~200s`, leaving `~7,880s` / `~131 min` of pure 8xH100 training + `~45s` BF16-precast dev scoring).

## Heterogeneous K=2 Inkling 2 Mini Ensemble Architecture (`<= 9,000s` Fast Lane)

Combines the two maximally orthogonal aspect ratios of `Inkling 2 Mini` (`/opt/start/arch/inkling_2_mini`) — both carrying **4 Full-32K global copy layers**, `BoundaryMSAR12`, `Canon-D SwiGLU` (Su, 2025, `kexue.fm/archives/11320`), pre-SwiGLU `x0_mlp_anchor=0.08` (`nanotb/438`, `sr-05/exp10`), all-layer orthonormal `DCT-II Split-Band FA3`, `SublayerScale(2.0, 0.5)`, `SmearGate`, `DualSurface` (folded), frozen scale-invariant `ArgsOnly-LSE0(8.0)` `head_bias`, SM90-fused `post_asym23` asymmetric logit softcap (`23 * sigmoid((raw + 5) / 7.5)`), SM90-fused `ls_nonargs=0.25`, `wsd_decay=0.78` (`stable_end=0.22`, linear decay, `mom_cooldown=1`), `z_loss=0.0`, `XSA=False`, exact post-softcap `2D_LP` + causal Empirical-Bayes `id_inv_tau[ids[t]]`, and `prepare_bf16_eval()` (BF16 linear precast excluding `rel_proj`):

| Member | Share | Geometry | Params | Full-32K Layers | WS=8 MuonH Pad | Seed / Curriculum Diversity |
|---|---:|---|---:|---|---:|---|
| `m0_fast16_d1024_b4` | `46%` (`~60m`) | `16L x 1024D`, `inter=3072`, `H=16, KV=4`, `blk=4`, `DenseVE-b4` | `284.52M` | `[3, 7, 11, 15]` (4/16) | **`0.00%`** (`192/192`) | `seed+0`, `lr=0.96`, `p=0.25/0.15`, `w=2.20/1.10` |
| `m1_wide12_d1536_b3` | `54%` (`~71m`) | `12L x 1536D`, `inter=4608`, `H=24, KV=4`, `blk=3`, `DenseVE-b3` | `461.75M` | `[2, 5, 8, 11]` (4/12) | `13.51%` (`#447` record) | `seed+202`, `lr=0.88`, `p=0.22/0.14`, `w=2.10/1.15` |

## Single-Pass Chunked 2-Fold OOF Hybrid Linear + PoE + Stage-2 `ens_id_inv_tau` (`train.py`, `model.py`)
1. Shared setup (`CopyTikTok V=32,768`, parallel retokenization/pretag, `AsyncMetadataScanner`, `DSIR-13` discovery, `head_bias`, `arg_cs`, `DualSurface` owner LUTs) executes **once** across both members (`~200s` total).
2. Each member runs collective-safe `none -> split -> full` VRAM probing, computes post-warmup `budget_s` so WSD linear decay finishes cleanly at `t_frac = 1.000`, and selects the best `Sphere-SWA / EDM2 Power-EMA` + post-softcap `2D_LP` + `id_inv_tau[ids[t]]`.
3. Stage-11 `calibrate_ensemble_hybrid_oof` fits simplex weights + `beta_geo in [0, 1]` + guarded `tau_ens` via 2-fold OOF CV over 48 repo-disjoint calibration docs (`val_sel + aux_cal`).
4. Stage-12 `fit_and_select_ens_id_inv_tau` fits a strictly causal post-ensemble `[V]` FP32 `ens_id_inv_tau[x_t]` table (`rcap=8.0`, Flat-EB `prior_n=64.0`, clamped `[0.60, 1.50]`) across balanced repo-disjoint 2-folds, accepting `ens_id_inv_tau.pt` only if BOTH folds improve OOS by `>= 1e-4` BPB.
5. Also directly validates `M0 (16L x 1024D)` + `M1 (12L x 1536D)` 8xH100 step times, inter-member Dynamo reset, and Stage-11/12 calibration live in the fast short queue before launching the 6h `exp17` K=3 flagship.
