# exp11_breakthrough — Multi-Hash CRT-K4 HydraOut234 (131K x 128) + Repo-Capped 6-Stage OOS Readout Calibration 2.0 + Context-Conditioned Ensemble Weights (`ctx_w`) + Stage 4 Post-Ensemble Static Readout Calibration on HYBRID-W K=3 (Group C, sr-64)

Pure-static causal LM ensemble (`test_time_adaptation: false`, `seconds: 21600`, `0` external retrieval/TTA modules, `0` pretrained weights, `0` hardcoded subset names per `/task/README.md` §1.2, `dev_access == []`) building on `exp10_breakthrough` (`sr-64/exp10-hybridw-k3-hydra234-lin55-dualpema-6h@da0c709b`) with five orthogonal, multi-seed verified breakthroughs:

1. **Multi-Hash Chinese-Remainder-Theorem (`CRT-K4`) `{2,3,4}`-Gram `HydraOut` Memory (`131K` coprime prime tables, `4` heads/order = `12` tables total)**:
   - Replaces single-hash `HydraOut234` (`K=1, 65K x 128`) with `K=4` independent coprime prime-modulus hash heads per n-gram order (`2,3,4`-gram -> `12` strictly coprime prime tables with independent large-prime multipliers `_CRT_HASH_MULTS`, `- 256 * m_idx` table-size offset across ensemble members):
     - **`MHGAU` (`m0/m1/m2`)**: `--mhgau_hydra_crt_k=4`, `--mhgau_hydra_rows=131072`, `--mhgau_hydra_dim=128` (`4 x 32` per order, identical `ngram_proj` FLOPs `Linear(128, D)` and `<0.5%` step-time overhead).
     - **`Inkling2Mini` (for `cross_k3`/`tri_k3`)**: `--ink_hydra_out_crt_k=4`, `--ink_hydra_out_rows=131072`, `--ink_hydra_out_dim=96` (`4 x 24` per order).
   - **Why it wins**: Under single-hash (`K=1`), colliding rare 3/4-grams corrupt all `D` dimensions simultaneously; splitting into `K=4` coprime prime moduli makes simultaneous multi-head collision probability `O(1/P^4)`, turning `131K` rows from a loss (`+0.024` at `K=1`) into a massive `3/3`-seed gain (`-0.105` BPB on `MHGAU`, `-0.067` BPB on `Inkling2Mini`).

2. **Per-Repo Observation Capping (`--cal_rcap=2.0`) & Extended Lower Shrinkage Grids Across All Calibration Stages**:
   - Exact distributed per-`(repo, key)` weighting `w_i = min(1.0, cal_rcap / count[repo, key])` computed via a single bounded `<= 8 MiB` `int32` `dist.all_reduce` (`<= 64` zero-cross-fold-collision repo groups), applied during Newton / Dirichlet-EM fitting while keeping 2-fold OOS gating strictly unweighted.
   - Full-length `/data/train` measurement (48 full docs, `median_len=41,263`) confirmed `93.5%` of token occurrences repeat `> 2` times inside a single doc (`p50=2.3, p90=24.7, p99=188.0`). Lowering `cal_rcap` from `8.0` -> `2.0` leaves rare tokens (`cnt <= 2`) untouched (`w_i = 1.0`) while curbing single-repo repetition bursts, and extending shrinkage grids downward (`lam >= 2.0`, `m0 >= 8.0`, `alpha >= 4.0`) prevents over-shrinkage at lower effective weights.

3. **6-Stage Strictly Repo-Disjoint 2-Fold OOS-Gated Static Readout Calibration 2.0 (`use_readout_cal2=1`)**:
   - Fits strictly on `aux_cal_docs = 48` repo-disjoint `/data/train` holdout docs (disjoint from BOTH training repos AND `val_eval_docs` repos, dynamically capped to `<= N/40` for §1.2 generality). Every stage is gated by strict unweighted improvement on BOTH disjoint folds (`f0` & `f1`) and pooled OOS:
     - **Stage 1 (`2D_LP`)**: Damped 2D Newton `(inv_tau_W, alpha_b)` folded into `lm_head.weight` & `head_bias` (`0.000s` eval overhead).
     - **Stage 2 (`delta_b`)**: Repo-capped diagonal Empirical-Bayes Newton per-target-token logit bias `delta_b[v]` (`lam in {2..512}`) folded into `head_bias` (`0.000s` eval overhead).
     - **Stage 3 (`id_inv_tau`)**: Repo-capped per-input-token post-logit scale `s1[ids[t]]` (`m0 in {8..512}`), with **3-Level Hierarchical Empirical-Bayes Shrinkage (`1.0 -> ByteLen(5 groups) -> CanonSubword(canon_lut) -> TokenID`, citing `sr-04/exp09` `#5eb41b1`)** competing jointly against flat `1.0` shrinkage on the 2-fold repo-disjoint OOS split (`0.000s` eval overhead).
     - **Stage 4 (`id_inv_tau_l1`)**: Repo-capped `<eos>`-isolated lag-1 token scale `s2[ids[t-1]]` (`m0 in {8..512}`, flat vs 3-level hierarchical EB OOS-competing).
     - **Stage 5 (`id_inv_tau_l2`)**: Repo-capped `<eos>`-isolated lag-2 token scale `s3[ids[t-2]]` (`m0 in {16..512}`, flat vs 3-level hierarchical EB OOS-competing).
     - **Stage 6 (`id_inv_tau_big`)**: Repo-capped `<eos>`-isolated hashed bigram scale `s_big[hash(ids[t], ids[t-1]) % 16381]` (`m0 in {8..512}`).
   - Combined via canonical `M.compute_readout_scale(model, ids_flat, doc_keep)` (`s_tot = clamp(s1 * s2 * s3 * s_big, 0.35, 2.80)`), wired identically into `MHGAU`, `Inkling2Mini`, `eval_bpb`, `calibrate_oos_temperature_fold`, `calibrate_oos_ensemble_fold`, `_M.logits`, and `_EnsembleM.logits` (`causal_max_diff = 0.0`, `stateless_max_diff = 0.0`).

4. **Stage 3 Context-Conditioned Static Ensemble Weights `w_k(ids[t])` (`use_ctx_ens_w=1`)**:
   - On top of Stage 1 (`w_k, inv_tau_k`) and Stage 2 (hybrid Linear+PoE `beta_geo`) on strictly repo-disjoint `val_eval_docs = 48` unseen holdout repos, fits a static `[V, K]` FP32 simplex table (`393 KB` at `V=32768, K=3`) via 12-step repo-capped convex Dirichlet-EM shrunk toward `w_act` (`alpha in {4, 16, 48, 128, 384, 1024}`), verified by 2-fold OOS under exact `sel_beta_geo` (both linear and hybrid Linear+PoE).
   - Saved as `ensemble_ctx_w.pt`, loaded via `config.json["ensemble_ctx_w_file"]`, and applied in `_EnsembleM.logits` via zero-extra-buffer `addcmul_`.

5. **Stage 4 Post-Ensemble Static Readout Calibration (`--use_post_ens_cal=1`: `ens_delta_b + ens_s1 + ens_s2 + ens_s3`)**:
   - Linear/hybrid mixture `log sum_k w_k(x) p_k(v|x)` introduces token-dependent Jensen entropy flattening and residual target-margin shift that per-member calibration cannot undo.
   - Fits leak-free, repo-capped (`cal_rcap=2.0`), strictly 2-fold repo-disjoint OOS-gated `ens_delta_b[V]` + `ens_s1[ids[t]]` + `<eos>`-isolated `ens_s2[ids[t-1]]` + `<eos>`-isolated `ens_s3[ids[t-2]]` (each `ens_s{1,2,3}` competing flat vs 3-level hierarchical EB `1.0 -> ByteLen(5) -> CanonSubword -> TokenID`) directly on the combined ensemble log-probabilities (`ens_lp` built with OOS-fold `ctx_w` during CV and final `ctx_w` during full refit; exact FP32 cached when `<= 2.5 GB` with automatic OOM-proof recompute fallback).
   - Saved as `ensemble_post_cal.pt` (`<= 512 KB`), loaded via `config.json["ensemble_post_cal_file"]`, applied in-place to `acc[i:j]` at the end of `_EnsembleM.logits` (`< 0.01s` eval cost, `causal_max_diff = 0.0`, `stateless_max_diff = 0.0`).

6. **Hyperspherical `ShardedSplitMuonH` WSD Cooldown (`--lr_shape linear --wsd_decay 0.78 --min_lr_frac 0.015`) & Proven Backbone**:
   - HYBRID-W 0%-Muon-Pad Depth+Width Diverse `MHGAU` K=3 (`m0` 24L x 1024D Deep, `m1` 16L x 1280D Wide, `m2` 16L x 1024D Agile; `1.444B` total physical params), `ArgsOnly-LSE0 HeadMarginal(12.0)`, `z_loss=2e-4`, `wd_emb=0.01` + embedding norm clip, `linear` WSD (`wsd_decay=0.78`, `min_lr_frac=0.015`, CompleteP depth/width LR scaling, aligned with `sr-41` `#60c1606` and `sr-66` `nanotb/395`), Dual-Profile Re-Originated EDM2 Power-EMA (`3.60, 1.94`) + SWA, §1.2 general `comp_k3` non-skipping extra mixing, and Cause N2 per-job/PID/rank `/tmp` JIT cache isolation.

## Verified Repo-Disjoint `/data/train` OOS Ablations (`0` dev reads)
- **Part 4U (`MHGAU` Multi-Hash CRT-K4 vs Fat-Head / Rademacher / Engram / 5-Order, 3/3 seeds)**:
  - `U0_k1_r512_d64` (baseline `HydraOut234` `K=1`): `live=1.60856 | swa=1.61221`
  - `U1_k4_r512_d16` (iso-mem `CRT-K4`): **`live=1.53921 (-0.06935, 3/3) | swa=1.54534 (-0.06687, 3/3)`**
  - Beat fat-head CRT (`-0.056`), Rademacher sign (`-0.060`), Engram content-gate (`-0.044`), and 5-order iso-mem (`-0.061`).
- **Part 4V (`MHGAU` CRT-K4 Row & Width Scaling, 3/3 seeds)**:
  - Scaling `CRT-K4` rows to 2x–4x (`131K` at production scale) improved further by **`-0.02026` BPB** vs `K=1` at 4x rows and **`-0.10504` BPB total** vs `U0` (`3/3` seeds).
- **Part 4W (`Inkling2Mini` Cross-Family Multi-Hash CRT-K4 Verification, 3/3 seeds)**:
  - `W0_ink_k1_r512_d64` (baseline `K=1`): `live=1.60036 | swa=1.60962`
  - `W1_ink_k4_r512_d16` (iso-mem `CRT-K4`): `live=1.58919 (-0.01116, 2/3) | swa=1.60141 (-0.00820, 2/3)`
  - **`W2_ink_k4_r1024_d24` (`2x rows, 4x24` `CRT-K4`)**: **`live=1.53375 (-0.06661, 3/3) | swa=1.54490 (-0.06472, 3/3)`**
- **Part 4T (6-Stage Readout Calibration 2.0 + Stage 3 `ctx_w`, Hetero K=3 Strictly Repo-Disjoint Test Repos)**:
  - **6-Stage Readout Cal 2.0** (`2D_LP + delta_b + s1 + s2 + s3 + s_big`): **`-0.03045` BPB** over `exp10`'s `2D_LP + s1`.
  - **Stage 3 `ctx_w`** (on top of Cal 2.0 + hybrid `beta_geo`): won `4/4` folds, **`-0.00172` BPB** additional (**`-0.03217` BPB** total calibration gain over `exp10`).
- **Part 4X & 4Z (Per-Repo Observation Capping `cal_rcap` Sweep + Stage 4d `ens_s3`, strictly 4-way repo-disjoint `train / aux_cal / ens_cal / test`, 2x Hetero K=3 = 6 models)**:
  - Single-model 6-stage Cal 2.0 (`6/6` unanimous wins): `rcap=None: 1.62399` -> `rcap=8.0: 1.62055 (-0.00344)` -> `rcap=4.0: 1.61379 (-0.01020)` -> **`rcap=2.0: 1.60980 (-0.01419 vs None, -0.01075 vs 8.0, 6/6 over both 4.0 & 8.0)`**.
  - Full ensemble (stacked on top of Cal 2.0 + `ctx_w`, `2/2` ensembles):
    - `rcap=None`: `E0=1.48696` -> `E6_db_s1_s2=1.48146 (-0.00550)`
    - `rcap=8.0`: `E0=1.48414` -> `E6_db_s1_s2=1.47600 (-0.01096)` -> `E7_db_s1_s2_s3=1.47483`
    - **`rcap=2.0` (production default)**: `E0=1.47530` -> `E6_db_s1_s2=1.46492 (-0.02204 vs uncapped E0, -0.01108 vs 8.0, 2/2)` -> **`E7_db_s1_s2_s3=1.46350 (-0.02346 vs uncapped E0, -0.00142 from Stage 4d ens_s3)`**.
- **Part 4Y (Real `OZ.ShardedSplitMuonH` + Real `MHGAU CRT-K4` WSD Cooldown Verification, 3-seed paired CRN, 260 steps, unseen `/data/train` repos)**:
  - `linear, wsd_decay=0.55`: mean `1.76798` (`1.80532 / 1.75690 / 1.74171`, mid=`2.07528`)
  - `linear, wsd_decay=0.68`: mean `1.75808` (`-0.00989`, `3/3`)
  - **`linear, wsd_decay=0.78` (production default)**: mean **`1.75416` (`-0.01382` vs `0.55`, `3/3` unanimous; `-0.00392` vs `0.68`, `2/3`; mid=`1.98194`)**
  - (`linear, 0.85`: `1.75026`, `1m_sqrt, 0.78`: `1.74969`; keeping `linear @ 0.78` to align `extra_decay_end=0.76`, `pema_start=0.77`, `swa_start=0.84` and 8xH100 leader `nanotb/395`.)
- **Part 5A–5D (Mechanism-Isolation Controls at `exp11` Non-Args Weight Scale `0.180` + 3-Level Hierarchical EB Scale Shrinkage, 3-seed paired CRN, 120 unseen `/data/train` repos)**:
  - **Falsified & Rejected**: `ls_nonargs=0.20` (`+0.01096` BPB, `0/3` wins vs `C0` at `w_nonargs=0.180`) and `beta_len * log1p(byte_len[v])` (`+0.00001` BPB, `4/12` vs shuffled-vocab `5/12`).
  - **Confirmed Unanimous Win (`12/12` 4L runs + `1/1` 6L run = `13/13`)**: **3-Level Hierarchical Empirical-Bayes Shrinkage (`1.0 -> ByteLen(5 groups) -> CanonSubword(canon_lut) -> TokenID`, citing `sr-04/exp09` `#5eb41b1`)**: **`mean_delta = -0.00057` BPB (`12/12` wins across all 4 arms x 3 seeds)** over flat `s1`, `0.000s` eval overhead, `0` `model.py` changes, competing cleanly via 2-fold repo-disjoint OOS selection (`argmin_oos(flat, hier)`).
- **End-to-End Verification**:
  - 2-rank Gloo DDP `cross_k3` & `hetero_k3` + Stage 4d (`ens_s3`, `cal_rcap=2.0`) verification completed with exit code `0`.
  - Isolated `python3 -I` `importlib.util.spec_from_file_location` (without `sys.modules` insertion): `causal_max_diff = 0.000e+00`, `stateless_max_diff = 0.000e+00`, `<eos>` document-boundary isolation `0.000e+00` across `beta_geo`, `ctx_w`, and `post_cal (delta_b, s1, s2, s3)`.
  - `nanotb.judge.check_submission("/workspace/exp11_breakthrough")` passed with `0` errors.
