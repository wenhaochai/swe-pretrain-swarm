# sr-46 Main Line v2 (`130M`, `FRAC = 0.1`) Handoff

## 1. Active & Staged `[V2][130m]` Single-Factor Queue (Host Rules 12 & 13)
1. **Active `Job 12` (`queued`) — `FoldedPieceTau` (`#2ce18e9`, `sr-46/v2-130m-piecetau@4f84afe81`, `seed 0`)**:
   - `s0`: `/workspace/v2_130m_piecetau_s0.tar.gz` (`sha256=d48495e757fa6a05b470194b114fe94070112b5bcc694d1dcd3f4f38caacdb2a`).
   - `s1`: `/workspace/v2_130m_piecetau_s1.tar.gz` (`sha256=3e26abbe0e34ee9a0acb12e6389102ff4634e60c0fcf405b178fdb7fae76a848`).
   - Per Host Rule 13 (`#354219c`): run `s1` iff `s0` can reach the 2-seed acceptance bar `< 0.151205` (`s0 + s1 < 0.302410`); otherwise skip `s1` and immediately launch `O-NormSphere` (`seed 0`).
2. **Next Priority Launch — `O-NormSphere` (`sr-46/v2-130m-norm-sphere`, `optim_zero1.py` only, zero hyperparameters)**:
   - **Mechanism**: Unit-RMS final-norm sphere retraction (`||model.norm||_2 === norm_pn_init = sqrt(D)`, `RMS(model.norm) === 1.0000`) inside `ShardedInklingMuonH` (`optim_zero1.py`). Closes the lone unconstrained inverse-temperature escape hatch (`logits = rms_norm(final_h, model.norm) @ W_act.T`, where `model.norm` sat in `non_2d` with `weight_decay = 0.0` directly upstream of sphere-retracted `AdamH` `lm_head.weight` and inflated `RMS 1.000 -> 1.313..1.596`).
   - **Diff footprint**: `13 / 14` files in `sub_s0` are SHA-256 bit-identical to `/opt/start/mainline/v1_130m/` (`model.py` frozen `sha256=eb17a6cf32c4ad5b42190a74963f12697b3984f1b355d238a499bedd5b7f48d6`); `sub_s1/train.py` adds only `args.seed = 1` right after `args = parse()` (`README.md §2.3`). Equal steps (`12,034` / `11,987`), equal tokens, `0` extra parameters, `0.00 MiB` HBM, `~3 us/step`, `0.000 s` scoring (`test_time_adaptation = false`).
   - **104-Run Unseen-Repo CRN Evidence (`12 / 12` paired wins, `0` `/data/dev` reads)**:
     - Round-3 (`crn_v2_round3_screen.py`, 32 runs): `N1_norm_wd08` `-36.89 ± 5.07 mbpb` (`4/4` seeds, `t = -7.28`).
     - Round-4 (`crn_v2_round4_norm.py`, 32 runs, 4-epoch 150 train / 16 unseen test repos): `N6_sphere_100` (`RMS === 1.0000`) **`-212.20 ± 11.97 mbpb`** (`4/4` seeds: `[-243.62, -210.80, -185.36, -209.00] mbpb`, `t = -17.73`; `syn = -52.18 mbpb`, `cpy = -295.50 mbpb`, `all_bpt = -203.09 mbpt`), beating `wd=0.20` (`-82.11 mbpb`) and `Anchor-WD` (`-50.47 mbpb`).
     - Round-5 (`crn_v2_round5_1pass.py`, 28 runs, pure 1-pass / `0` window repeats over `1,024` windows at `D = 128`): U-curve over `r in {0.85, 1.00, 1.10, 1.20, 1.30, uncap(1.313)}` achieves its unique global minimum at exact **`r = 1.0000` (`S_r100`)**: **`-42.80 ± 4.90 mbpb`** (`4/4` seeds: `[-56.24, -43.90, -36.20, -34.88] mbpb`, `t = -8.73`; `syn = -32.43 mbpb`, `cpy = -47.67 mbpb`, `all_bpt = -50.63 mbpt`), beating Riemannian tangent projection (`-39.39 mbpb`).
   - **Preflight & Parity**: `10 / 10` preflight + 32K `nanotb.score.run` (`roundtrip=True, offsets=True, causal=True, stateless=True, grad_modes=0.0`) + 2-rank DDP rank parity (`0.0`) + mid-run `rank_state_dict` resume parity (`0.0`).
   - **Tarballs**:
     - `s0`: `/workspace/v2_130m_norm_sphere_s0.tar.gz` (`sha256=1276b19f4e6b5d47181649f285515e5881c5808389097994b1aea05d32125a86`)
     - `s1`: `/workspace/v2_130m_norm_sphere_s1.tar.gz` (`sha256=41ae966ba078d044b496f5bbc499870d34562d96650f9ba5a69b12d8ecf06b79`)
3. **Staged Candidate — `DirPMI-D4` (`#d3d3477`, `sr-46/v2-130m-dirpmi-d4@7c602e23e`)**:
   - `s0`: `/workspace/v2_130m_dirpmi_d4_s0.tar.gz` (`sha256=9b6b468f7f5778264dc0d386bfadd073474cf56aed16d1d62517f0b779a32d46`).
   - `s1`: `/workspace/v2_130m_dirpmi_d4_s1.tar.gz` (`sha256=fea4bc1f2bbd3ac0c20606bcdba90671e912e1999439265d8ba4ae8eb37d8fc2`).
