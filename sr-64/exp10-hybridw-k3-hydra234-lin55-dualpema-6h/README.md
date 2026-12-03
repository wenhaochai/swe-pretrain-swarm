# exp10_breakthrough — HYBRID-W Depth+Width Diverse MHGAU K=3 + HydraOut234-4x (65K x 128 CRT) + HeadMarginal(12.0) + L3 Linear-WSD + Dual-Profile Power-EMA + Comp-K3 Non-Skipping Extra (Group C, sr-64)

Pure-static causal LM ensemble (`test_time_adaptation: false`, `seconds: 21600`, `0` external retrieval/TTA modules, `0` pretrained weights, `0` hardcoded subset names per `/task/README.md` §1.2, `dev_access == []`) synthesizing:
1. **HYBRID-W 0%-Muon-Pad Depth+Width Diverse `MHGAU` K=3 (`1.369B` physical params, `fused=True` & `0.00%` ZeRO-1 Muon pad on all 3 members, `act_cost > 22` -> OOM-proof `B=8` at `32K`)**:
   - **`m0` (`0.36`, Deep-24L, `482.9M`)**: `24L x 1024D x 2560M`, `16H/16KV`, `rope=1e6`, `holo=(0.28,0.58,0.86)`, `win=(1024,2048,4096,8192,2048,-1)`, CRT `HydraOut234 65536x128`, `extra_mix_prob=0.60`, `comp_k3 m0`.
   - **`m1` (`0.35`, Wide-16L, `508.1M`)**: `16L x 1280D x 3072M`, `20H/20KV`, `rope=5e5`, `holo=(0.35,0.65,0.82)`, `win=(2048,4096,8192,-1)`, CRT `HydraOut234 65440x128`, `extra_mix_prob=0.65`, `comp_k3 m1`.
   - **`m2` (`0.29`, Agile-16L, `378.0M`)**: `16L x 1024D x 3072M`, `16H/16KV`, `rope=7.5e5`, `holo=(0.42,0.70,0.90)`, `win=(512,2048,4096,8192,-1)`, CRT `HydraOut234 65344x128`, `extra_mix_prob=0.65`, `comp_k3 m2`.
2. **Pre-Head Output Residual `HydraOut234-4x` (`65K` coprime CRT rows, `dim=128`, `2+3+4`-gram, `wd_emb=0.01`, embedding norm clip) + `ArgsOnly-LSE0 HeadMarginal` (`mass=12.0`) + `z_loss=2e-4`** (no logit softcap).
3. **`L3_lin55` Linear WSD + CompleteP Depth/Width LR Scaling**: `lr_shape=linear`, `wsd_decay=0.55`, `min_lr_frac=0.015`, `lr_mult=1.00`, `depth_scale=(12/max(12,L))^0.25` (`0.8409` on 24L `m0`, `0.9306` on 16L `m1/m2`), width scale `(512/D)^0.5`, `anneal_min=0.15`.
4. **Dual-Profile Re-Originated EDM2 Power-EMA (`pema_gammas="3.60,1.94"`, `pema_start=0.77`, `pema_every=20`) + `SWA` (`swa_start=0.84`, `alphas=(0.5, 0.75, 1.0)`)**: ZeRO-1 sharded FP32 (~380 MiB/profile), strict OOS selection on unseen holdout repos.
5. **Per-Member Strictly Repo-Disjoint 2-Fold OOS Static Readout Calibration (`2D_LP` + `post_id_inv_tau`) + Unseen-Repo K=3 Hybrid Linear+PoE Ensemble Calibration**:
   - Reserves `aux_cal_docs = 48` strictly repo-disjoint `/data/train` holdout docs (disjoint from BOTH training repos AND `val_eval_docs` repos, dynamically capped to `<= N/40` for §1.2 generality).
   - **Stage A (`2D_LP`)**: 6-step exact damped 2D Newton for `(inv_tau_W, alpha_b)` on `z = inv_tau_W * (h W^T) + alpha_b * head_bias`, folded directly into `lm_head.weight` & `head_bias` (`0.000s` eval overhead), gated by strict split-half OOS improvement on BOTH disjoint folds.
   - **Stage B (`post_id_inv_tau`)**: 6-step Empirical-Bayes Newton static `[V]` FP32 per-input-token post-logit temperature `s[ids[t]]` (`z' = s[ids[t]] * z`, shrinkage `m_0 in {24, 48, 96, 192, 384}` selected by 2-fold OOS), gated by strict split-half OOS improvement (`even >= 1e-4`, `odd >= 1e-4`, `pooled >= 2e-4`), `<0.04s` eval overhead, `causal_diff = 0.0`, `stateless_diff = 0.0`.
   - Followed by leak-free `calibrate_oos_ensemble_fold` (`weights`, `inv_taus`, `beta_geo`) on the separate `val_eval_docs = 48` unseen holdout repos.
6. **High-Coverage §1.2 General `comp_k3` Extra Partitioning + Non-Skipping `StageLoader` Primary Cursor + Full Extra Loss Weights (`1.0 / 1.0 / 1.0`)**: keeps `>= 75%` of discovered subsets per member, `100%` union across K=3, and `0%` skipped primary `/data/train` bins under `+extra/` mixing, with Cause N2 unconditional per-job/PID/rank `/tmp` `TMPDIR` & Triton/Inductor JIT cache isolation.

## Verified Repo-Disjoint `/data/train` OOS Ablations (`2/2` seeds each, `0` dev reads)
- **Part 4G (HydraOut234 on MHGAU)**: `HydraOut234` (`-0.01029` live, `-0.01103` SWA, `2/2` seeds) beats baseline MHGAU; `HydraOut234-4x` (`65K` rows) improves further to `-0.01858` live / `-0.01993` SWA (`2/2`).
- **Part 4H (Embedding Regularization)**: `wd_emb=0.01` + embedding norm clip (`-0.0049` BPB, `2/2` seeds).
- **Part 4I (Logit Softcap vs Z-Loss + HeadBias)**: `z_loss=2e-4 + head_bias` without softcap (`live=1.46372, swa=1.47540`) beats all softcap variants by `-0.03110` to `-0.17622` BPB (`2/2` seeds) -> softcap rejected.
- **Part 4J (LR Schedule on HydraOut234-4x Champion)**:
  - `L0_exp10` (`1m_sqrt, wsd=0.35, min_lr=0.050, lr_mult=0.86`): `live=1.46552`, `swa=1.47242`
  - `L1_395_lin78` (`linear, wsd=0.78, min_lr=0.015, lr_mult=1.00`): `live=1.46055 (-0.00497, 2/2)`, `swa=1.46943 (-0.00299, 2/2)`
  - `L2_1msq55` (`1m_sqrt, wsd=0.55, min_lr=0.015, lr_mult=1.00`): `live=1.45867 (-0.00685, 1/2)`, `swa=1.46856 (-0.00387, 1/2)`
  - **`L3_lin55` (`linear, wsd=0.55, min_lr=0.015, lr_mult=1.00`)**: **`live=1.45792 (-0.00760, 2/2)`**, **`swa=1.46144 (-0.01098, 2/2)`** (undisputed winner).
- **Part 4K & 4L (HydraOut234 Capacity + HeadBias Mass Stacking on `L3_lin55`)**:
  - `K1_2x_rows` (`131K` rows): `+0.02405` live / `+0.02816` SWA (`0/2` -> rejected; keep `65K` CRT rows).
  - `L1_dim2x_hb8` (`dim=128, hb=8.0`): `live=1.45073 (-0.00719, 2/2)`, `swa=1.45180 (-0.00964, 1/2)`.
  - **`L2_dim2x_hb12` (`dim=128, hb=12.0`)**: **`live=1.42805 (-0.02987, 2/2)`**, **`swa=1.43152 (-0.02992, 2/2)`** (clean U-shaped interior optimum beating both `hb=8.0` and `hb=16.0` on 2/2 seeds!).
  - `L3_dim2x_hb16` (`dim=128, hb=16.0`): `live=1.44593 (-0.01200, 2/2)`, `swa=1.44352 (-0.01792, 2/2)`.
- **Part 4M (`z_loss` & `hydra_gate_init` Interior Optimum on Part 4L Champion)**:
  - **`M0_base` (`z_loss=2e-4, hydra_gate_init=0.25`)**: **`live=1.42805`**, **`swa=1.43152`** (beats all alternatives on `2/2` seeds, live & SWA).
  - `M1_z5e5` (`z_loss=5e-5`): `live=1.44543 (+0.01738, 0/2)`, `swa=1.44484 (+0.01332, 0/2)`.
  - `M2_z5e4` (`z_loss=5e-4`): `live=1.44186 (+0.01381, 0/2)`, `swa=1.44870 (+0.01718, 0/2)`.
  - `M3_hg50` (`hydra_gate_init=0.50`): `live=1.44651 (+0.01846, 0/2)`, `swa=1.44246 (+0.01094, 0/2)`.
- **Part 4N (3-Way Strictly Repo-Disjoint `/data/train` OOS Readout Calibration on Part 4M Champion, 3 Seeds + K=3 Ensemble)**:
  - **Single-member mean (3/3 seeds strictly unseen test repos)**:
    - `raw`: `1.61689` | `1D_tau`: `1.61730 (+0.00041)`
    - `2D_LP`: `1.60766 (-0.00964 vs 1D, 3/3 seeds)`
    - `post_id_inv_tau`: `1.59121 (-0.02609 vs 1D, 3/3 seeds)`
    - **`2D_LP + post_id_inv_tau` (COMBINED)**: **`1.57796 (-0.03935 vs 1D, 3/3 seeds — super-additive!)`**
  - **K=3 Calibrated Ensemble (strictly unseen test repos)**:
    - `ens_raw`: `1.45168` -> `ens_cal` (`w, inv_tau, beta_geo`): `1.43055 (-0.02113)`
    - `ens + post_id`: `1.41448 (-0.01607 vs ens_cal)`
    - **`per-member post_id_inv_tau + ens_cal`**: **`1.41074 (-0.01981 on top of calibrated K=3 ensemble!)`**
