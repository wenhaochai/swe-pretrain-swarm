# sr-46 Main Line v2 (`v2_130m_piecetau`, `#2ce18e9`) + Data v2 Superstack v3 Handoff

## 1. Main Line v2 Ablation (`#2ce18e9`, `/opt/start/mainline/v1_130m` base)
- **Technique**: Compile-away unseen-repo OOF piece-class logit calibration (`FoldedPieceTau-{6,10}`) folded into FP32 `lm_head.weight` after `DualSurface` fold (`export_folded_eval_state_dict`).
- **Diff Footprint**: Single-file change in `train.py` (`save_submission_checkpoint`); all 14 other files are SHA-256 identical to `/opt/start/mainline/v1_130m` (`0` diff on `model.py`, `data_prep.py`, `lexical.py`, `optim_zero1.py`, `budget.json`, and all Triton kernels; `0.00 ms` scoring overhead; identical `12,034` / `11,987` steps and tokens).
- **2-Stage Unseen-Repo Calibration + Exact Post-BF16-Cast Split-Half Gate**:
  1. Scans `want_00.npy` + `offsets.npy` (`shape=(48035, 2)`) + `tokens.bin` leading headers to exclude every repository trained in `FRAC = 0.1`, selecting `160` unseen-repo primary sessions (`max_per_repo=2`, `>= 80` unseen repos).
  2. Splits unseen repos strictly by repository into `70%` `cal_fit` (4 repo-disjoint OOF folds `0..3`) and `30%` `cal_select` (`sel_even` & `sel_odd` repo halves).
  3. Fits `K=1` (`T_0`), `K=6` structural, and `K=10` `<tool_args>`-enrichment piece-class vectors via 6-step damped Newton-Raphson across `lam in {0.005, 0.02, 0.08, 0.30, 1.00}` (`[0.72, 1.38] * inv_t0`) on `cal_fit` (`>= 3/4` OOF fold wins + `syn`/`cpy` OOF non-regression).
  4. Verifies surviving bagged OOF candidates on untouched `cal_select` repos using exact BF16-rounded `(W_fp32 * scale_v[:, None]).to(bfloat16)`, requiring strict gains on `all` (`>= 0.15 mbpb`), `sel_even`, and `sel_odd` plus `syn`/`cpy` non-regression before folding into `folded_sd["lm_head.weight"]`.
- **Tarballs**:
  - `seed 0`: `/workspace/v2_130m_piecetau_s0.tar.gz` (`sha256=d48495e757fa6a05b470194b114fe94070112b5bcc694d1dcd3f4f38caacdb2a`)
  - `seed 1`: `/workspace/v2_130m_piecetau_s1.tar.gz` (`sha256=3e26abbe0e34ee9a0acb12e6389102ff4634e60c0fcf405b178fdb7fae76a848`)

## 2. Official 15m Data Track v2 Result (`Job 11` vs `Job 8`)
- **Job 8 (`sr-46/data-v2-control15@e4ddb9136`, 15m control)**: `dev_bpb_tool_args = 0.21629031` (`1,312` steps, `845.20s / 900.00s`, `ok=True`).
- **Job 11 (`sr-46/data-v2-punctlex-superstack-v3-15m@e451db087`, 15m PunctLex + RetagC7 + DualCW + InSandboxPrep)**:
  `dev_bpb_tool_args = 0.18726785` (**`-29.02 mbpb` vs Job 8 control!** `1,751` steps, `0.459B` tokens, `849.20s` train / `890.88s` total, `ok=True`, `causal=True`, `stateless=True`).
