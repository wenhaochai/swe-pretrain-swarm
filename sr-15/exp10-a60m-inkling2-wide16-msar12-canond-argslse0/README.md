# `sr-15/exp10-a60m-inkling2-wide16-msar12-canond-argslse0` — Group A 1-Hour Pure-Static Inkling 2 Mini + `MSAR-12` + `Canon-D` + `<tool_args>` `lse=0` Prior

## Summary
Pure-static from-scratch causal LM built on `exp09` (`Inkling 2 Mini` unlooped `Wide-16L`, `3:1` Hybrid, `4` Full-32K, `D = 1280`, Boundary `MSAR-12`) per the `2026-12-02` `16:10 / 17:00 UTC` NextTransformer + 1-pass Inkling directives and `03:55 UTC` single-component isolation + incremental stacking rule:

1. **60-Run (`15` Arms x `4` Seeds) Unseen-Repo CRN Isolation & Incremental Stack Suite (`/data/train` only, `0` dev-split reads)**:
   - Evaluated on `24` unseen `/data/train` repositories across `4` paired seeds `{0, 1, 2, 3}` (`none_grads == 0`, `causal_diff == 0.0` on all `60` runs):
     - `R3_0_exp09_ctrl` (`exp09` `Wide-16L + MSAR-12` control): `[1.01732, 0.99033, 1.02074, 0.93925]` -> **`0.99191`**
     - **`R3_5_canon_d` (`NextTransformer` `Canon-D` alone)**: `[1.01278, 0.98023, 1.01085, 0.91139]` -> **`0.97881` (`-0.01310` BPB, `4/4` wins)**
     - **`R3_2_args_lse0` (`<tool_args>` `lse=0` log-marginal `head_bias` alone, `mpt=8.0`)**: `[0.99610, 0.96812, 0.98393, 0.88519]` -> **`0.95833` (`-0.03358` BPB, `4/4` wins)**
     - **`R3B_1_args_canon` (`args_lse0 + canon_d` incremental stack)**: `[0.99792, 0.96061, 0.97162, 0.87644]` -> **`0.95165` (`-0.04026` BPB vs `exp09_ctrl` `4/4` wins, `-0.02716` vs `canon_d` `4/4` wins, `-0.00669` vs `args_lse0` `3/4` wins)**
     - **`R3B_1_args_canon + calB` (out-of-sample unseen-repo `inv_tau` calibration)**: `[0.99728, 0.96050, 0.97128, 0.87596]` -> **`0.95126` (`-0.04065` BPB vs `exp09_ctrl`, `4/4` OOS wins over uncalibrated `R3B_1_args_canon`)**
     - Tested & rejected on `exp09` trunk: `Hydra` hashed `{2,3}`-gram depth memory (`+0.00633`, `1/4`), `SublayerScale(2.0, 0.5)` (`+0.01808`, `1/4`), `LexSym` (`+0.00064`, `2/4`), `Smear` (`-0.00400`, `2/4`), `asym23` (`+0.14215`, `0/4`), and 3-way `+ blexmix_all` (`0.95357`, `+0.00192` worse than `R3B_1_args_canon` due to unigram-prior overlap with `args_lse0`).

2. **Architecture & SM90 Kernel Details**:
   - **`Canon-D` (`--use_canon_d 1`)**: Unit-gain zero-init `<eos>`-isolated 4-tap causal depthwise conv (`inkling_static_sconv.unit_sconv` + `_GateUpCombined`) on packed MLP `[gate, up]` (`2 * I = 7680`) before capped SwiGLU (`+491,520` FP32 scalar params = `+0.118%`, `0` 2D matrices, `0.00%` 8-GPU Muon padding preserved, exact step-0 identity).
   - **`<tool_args>` `lse=0` Log-Marginal `head_bias` (`--use_args_lse0_prior 1 --args_prior_mpt 8.0`)**: Computed strictly on repo-disjoint native `/data/train` docs (`marginal.py`, `logsumexp(head_bias) == 0.0`), added in exact FP32 inside the 64 KiB BF16 SMEM `396`-CTA SM90 CE kernel (`HAS_HEAD_BIAS` + `read_pair` in `cuda_kernels.py`, collective-safe `verify_dense_bf16_ce` parity gate) and matched at inference by 4,096-row tiled FP32 readout in `_M.logits`.
   - **Post-Tournament Unseen-Repo `inv_tau` Calibration (`--calibrate_inv_tau 1`)**: Single-pass strictly convex 1D readout temperature fit on unseen held-out `/data/train` repos (`val_curve_docs`, `<0.5s`), folded into `lm_head.weight` and `head_bias` only if out-of-sample gain exceeds `1.5e-4` BPB.

3. **Pure-Static Fast-Lane Compliance**:
   - `budget.json`: `{"test_time_adaptation": false}`.
   - Strictly static `load(ckpt_dir)` and stateless causal `logits(ids)` (`0` dev-split reads).
