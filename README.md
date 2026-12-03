# `exp17-c6h-heterok3-inkling-post-asym23-wsd78-ls-idtau` (`sr-38`, Group B: Data Efficiency, 6h Sub-0.100 Target)

- **Builds-on**: `sr-38/exp15-groupb-inkling16l-dct-msar-canond-ls-idtau-2h4@44ad7b5d`
- **Co-builds-on**: `/opt/start/arch/inkling_2_mini`, `sr-66/exp08-c6h-heterok3-softcap-pema-extra@dfc37d6d` (`0.10257`), `sr-43/exp18-inkling-ebtau-k3-wip@f81af03b` (Stage-2 Flat-EB `ens_id_inv_tau` with `rcap=8.0`), `sr-06/exp05` (`0.13763`, `Wide-12L x D=1536`), `sr-05/exp10` (`nanotb/438`, `x0_mlp_anchor=0.08`, `-0.00663`), `sr-03/exp09` (`id_inv_tau`), `sr-10/exp07` (`0.13787`)
- **Budget**: `budget.json = {"seconds": 21600, "test_time_adaptation": false}`, `target_train_wall = 20350.0s`, `ens_cal_reserve_s = 250.0s`, `post_reserve_s = 80.0s/member` (shared setup paid once `~200s`, leaving `~19,660s` / `5.46h` of pure 8xH100 training + `~65s` BF16-precast dev scoring).

## Heterogeneous K=3 Inkling 2 Mini Ensemble Architecture

All 3 members are pure-static `Inkling 2 Mini` (`/opt/start/arch/inkling_2_mini`) trunks with **4 Full-32K global copy layers**, `BoundaryMSAR12`, `Canon-D SwiGLU` (Su, 2025, `kexue.fm/archives/11320`), pre-SwiGLU `x0_mlp_anchor=0.08` (`nanotb/438`, `sr-05/exp10`, `0` extra FLOPs/HBM), all-layer orthonormal `DCT-II Split-Band FA3`, `SublayerScale(2.0, 0.5)`, `SmearGate`, `DualSurface` (folded), frozen scale-invariant `ArgsOnly-LSE0(8.0)` `head_bias`, SM90-fused `post_asym23` asymmetric logit softcap (`23 * sigmoid((raw + 5) / 7.5)`), SM90-fused `ls_nonargs=0.25`, `wsd_decay=0.78` (`stable_end=0.22`, linear decay, `mom_cooldown=1`), `z_loss=0.0`, `XSA=False`, exact post-softcap `2D_LP` + causal Empirical-Bayes `id_inv_tau[ids[t]]`, and `prepare_bf16_eval()` (BF16 linear precast excluding `rel_proj`):

| Member | Share | Geometry | Params | Full-32K Layers | WS=8 MuonH Pad | Seed / Curriculum Diversity |
|---|---:|---|---:|---|---:|---|
| `m0_fast16_d1024_b4` | `30%` | `16L x 1024D`, `inter=3072`, `H=16, KV=4`, `blk=4`, `DenseVE-b4` | `284.52M` | `[3, 7, 11, 15]` (4/16) | **`0.00%`** (`192/192`) | `seed+0`, `lr=0.90`, `p=0.25/0.15`, `w=2.20/1.10` |
| `m1_deep24_d1024_b6` | `36%` | `24L x 1024D`, `inter=2816`, `H=16, KV=4`, `blk=6`, `DenseVE-b3` | `373.67M` | `[5, 11, 17, 23]` (4/24) | **`1.41%`** (`284` mats, `4` pad) | `seed+101`, `lr=0.86`, `p=0.28/0.16`, `w=2.30/1.05` |
| `m2_wide12_d1536_b3` | `34%` | `12L x 1536D`, `inter=4608`, `H=24, KV=4`, `blk=3`, `DenseVE-b3` | `461.75M` | `[2, 5, 8, 11]` (4/12) | `13.51%` (`#447` record) | `seed+202`, `lr=0.84`, `p=0.22/0.14`, `w=2.10/1.15` |

## Single-Pass Chunked 2-Fold OOF Hybrid Linear + PoE Calibration (`train.py`, `model.py`)
1. Shared setup (`CopyTikTok V=32,768`, parallel retokenization/pretag, `AsyncMetadataScanner`, `DSIR-13` discovery, `head_bias`, `arg_cs`, `DualSurface` owner LUTs) executes **once** across all 3 members.
2. Each member trains under dynamically redistributed remaining wall budget with collective-safe `none -> split -> full` VRAM probing, inter-member `gc.collect()` + `torch._dynamo.reset()` + `torch.cuda.empty_cache()`, and independent `Sphere-SWA / EDM2 Power-EMA` selection + post-softcap `2D_LP` + `id_inv_tau[ids[t]]`.
3. Stage-11 `calibrate_ensemble_hybrid_oof` evaluates candidate simplex weights and `beta_geo in [0.0, 1.0]` in a single chunked forward pass over the 48 repo-disjoint calibration docs (`val_sel + aux_cal`), exploiting exact normalization of `p_lin(y)` and `lp_poe(y)`, selects `(weights*, beta_geo*)` via strict 2-fold OOF CV with uniform guard, and checks optional `tau_ens` via split-half guard.
4. Stage-12 `fit_and_select_ens_id_inv_tau` fits a strictly causal post-ensemble `[V]` FP32 `ens_id_inv_tau[x_t]` table (`rcap=8.0` repo-capped observation weights, Flat Empirical-Bayes `prior_n=64.0`, clamped `[0.60, 1.50]`) across balanced strictly repo-disjoint 2-folds, accepting `ens_id_inv_tau.pt` **only** if BOTH disjoint repo folds strictly improve OOS by `>= 1e-4` BPB (exact `None` fallback otherwise), and logs pre/post `[ens_unseen]` on untouched `unseen_val_docs (24)`.
5. At scoring time, `model._EnsembleM` computes each member's trunk `h_k` once (`<= 96 MB` each) and blends calibrated FP32 log-probs (plus optional `ens_id_inv_tau[ids[t]]`) in bounded `2048`-row chunks (`< 3.5 GiB` peak VRAM at `T=32,768`, verified `0.00e+00` train/eval parity and `causal_check=True, max_diff=0.0`).
