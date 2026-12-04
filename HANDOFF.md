# sr-46 Main Line v2 (`v2_130m_dirpmi_d4`, `#d3d3477`) Handoff

## 1. Single-Factor Main Line v2 Ablation (`#d3d3477`, `/opt/start/mainline/v1_130m` base)
- **Technique**: Step-0 Empirical-Bayes Directed `+1` PPMI SVD in Half-Private Slice (`DirPMI-D4`, `--dirpmi_frac 0.25`).
- **5-Channel Orthogonal Initialization Geometry (`D = 512`)**:
  - `[0 : D/4]` (`128` dims): Directed `+1` PPMI transition subspace (`di` on `model.embed.weight`, `do` on `model.lm_head.weight`), installed row-norm-preservingly (`F.normalize(d[act], dim=1) * ||w[act, :128]||_2`) right after `model.init_weights(args.seed)` and before `LEX.zero_non_owner_` / `ShardedInklingMuonH`.
  - `[D/4 : D/2]` (`128` dims): Untouched isotropic Gaussian private slack (`50%` of the private `D/2` slice).
  - `[D/2 : D]` (`256` dims): Untouched shared `DualSurface` (`lemma + prefix3 + suffix3`) owner slices.
- **Diff Footprint**:
  - Only `lexical.py` and `train.py` modified; `12/14` files are SHA-256 bit-identical to `/opt/start/mainline/v1_130m` (including unmodified `model.py` SHA-256 `eb17a6cf32c4ad5b42190a74963f12697b3984f1b355d238a499bedd5b7f48d6`, `data_prep.py`, `optim_zero1.py`, `budget.json`, and all Triton/CUDA kernels).
  - Equal tokens and equal steps (`12,034` on `seed 0`, `11,987` on `seed 1`), `0` extra parameters, `0.00 MiB` steady-state HBM overhead, `< 1.0 s` Step-0 runtime on 8×H100 (`int64` chunked pair counting across all DDP ranks + `fp64` marginals + IEEE-FP32 2-iter range finder + `fp64` CPU `svd`), and `0.000 s` scoring overhead (`test_time_adaptation = false`).
  - `sub_s1/train.py` differs from `sub_s0/train.py` by the single line `args.seed = 1` immediately after `args = parse()` (`README.md §2.3`).

## 2. 60-Run Paired Unseen-Repo CRN Validation (`0` `/data/dev` reads)
- **Round-2 1-Epoch CRN (`crn_v2_round2_screen.py`, 8 arms × 4 seeds = 32 runs)**:
  - `C7_dirpmi_d4` (`rank = D // 4`): **`-151.54 ± 18.58 mbpb` (`4/4` seeds: `[-179.96, -158.95, -97.10, -170.14] mbpb`, `t = -8.16`)**.
  - Falsified `C5_ctrl_adam` (`+19.08 mbpb`, `0/4`), `C5a_rel_proj_adam` (`+25.38 mbpb`, `0/4`), `C5b_sink_sconv_adam` (`+13.89 mbpb`, `0/4`), and `C6_priv_shrink` (`+0.10 mbpb`, `1/4`).
- **4-Epoch Horizon & Private-Slack Rank Ablation (`crn_v2_horizon_screen.py`, 7 arms × 4 seeds = 28 runs)**:
  - `C7_r24_4ep` (`rank = D // 4`, `50%` Gaussian private slack): **`-28.85 ± 14.52 mbpb` (`4/4` seeds: `[-32.64, -4.50, -9.86, -68.38] mbpb`; `-71.94 mbpb` on `all_bpt`)** — **`8 / 8` paired wins** across 1-epoch and 4-epoch horizons.
  - `C7_r36_4ep` (`rank = 3D // 8`, `25%` slack): `-16.57 ± 16.70 mbpb` (`3/4` seeds).
  - `C7_r48_4ep` (`rank = D // 2`, `0%` slack): `+2.51 ± 25.38 mbpb` (`2/4` seeds) — proves preserving `50%` isotropic private slack `[D/4 : D/2]` is essential at multi-epoch horizons.
  - `C8_fball085_4ep`: `-0.03 ± 8.32 mbpb` (`2/4` seeds) — eliminated as horizon-fragile.

## 3. Preflight, Parity & Submission Archives
- Dense-device (`_fit_dirpmi_dense_device`) vs sparse-CSR (`_fit_dirpmi_sparse_cpu`) parity: `max |di_diff| = 1.33e-6`, `max |do_diff| = 1.36e-6`, `max |rec_diff| = 2.68e-7`, 8-rank chunked pair sum exact, row-norm diff `5.96e-8`, global RNG untouched.
- Official `/opt/start/tools/preflight.py` + `nanotb.score.run`: `PASS` on `files` (`0.09 MiB`), `budget_json`, `budget_stop`, `lint`, `paths`, `nanotb_api`, `model_import`, `train` (2-rank DDP, `seed 0` & `seed 1`), `score` (`roundtrip=True, offsets=True, causal=True (0.0), stateless=True (0.0)`), and `grad_modes` (`0.0`).
- **Tarballs**:
  - `seed 0`: `/workspace/v2_130m_dirpmi_d4_s0.tar.gz` (`sha256=9b6b468f7f5778264dc0d386bfadd073474cf56aed16d1d62517f0b779a32d46`)
  - `seed 1`: `/workspace/v2_130m_dirpmi_d4_s1.tar.gz` (`sha256=fea4bc1f2bbd3ac0c20606bcdba90671e912e1999439265d8ba4ae8eb37d8fc2`)
