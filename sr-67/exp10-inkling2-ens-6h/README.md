# `sr-67/exp10-inkling2-ens-6h` — `[C][6h]` Pure-Static `K=3` Heterogeneous `1`-Pass Inkling 2 Mini Ensemble (`18L×1024D` + `24L×1024D` + `18L×1280D`) + Fourier-FA3 + Full-32K XSA + Fused Canon-D + CV Simplex & `tau_ens`

Group C (`sr-67`) **6-hour (`budget.json = {"seconds": 21600, "test_time_adaptation": false}`)** pure-static scale-and-merge submission built strictly on faithful `1`-pass **Inkling 2 Mini** (`5:1` sliding-1024:full-32K, K/V short conv, relative-lag bias via All-Layer Orthonormal DCT-II Split-Band FA3 `near=64, freqs=32`, Block AttnRes, norm-preserving `ShardedInklingMuonH` + Linear WSD).

## Offline Unseen-Repo Ablation Evidence (Waves 1–3, `/data/train` 239 train vs 79 unseen repos, 2 seeds `[1337, 2027]`)

1. **Wave 1 + Wave 2 (15 arms × 2 seeds)**: Locked champion trunk `A0_exp08` (`blk=6, off=5, Boundary MSAR-12, Canon-D, BoundaryLexMixV(lex=6), SublayerScale=OFF, mlp_x0=0, ao_s111 head_bias`) ranked **#1/15** (`3.09407` mean `tool_args`).
2. **Wave 3 Part A (iso-step 50, 2 seeds)**:
   - **`C2_xsa_full_50`** (Exact Per-Head Value-Self-Exclusion `out - <out, v_hat> v_hat` on Full-32K layers): **`3.09169` (`-0.00238`, 2/2 seeds)** vs `C0_base_50` (`3.09407`) — zero extra parameters, `<0.2%` FLOPs, zero GQA `repeat_interleave` allocation, strictly causal (`0.0`) & stateless (`0.0`).
   - `C1_dct_n4_f4_50` (`sr-72` DCT-II projection on `rel_proj.weight`): `3.09196` (`-0.00212` `tool_args`, `-0.00917` `all`, `1/2` seeds) — verified quality parity; now enabled via H100-proven `inkling_attn_fourier.py` (`near=64, freqs=32`, `sr-03` `#399` `5,994` steps/1h, `0.14028`) across all 3 `hd=64` members (`+35%` throughput -> `~10k-12.5k` steps/member).
3. **Wave 3 Part B (FLOP-matched 120-step-equiv scaling law, 2 seeds)**:
   - **`K=3` heterogeneous (`12Lx64D + 16Lx64D + 12Lx80D`)** beats **`K=2` (`12Lx64D + 16Lx64D`)** by **`-0.03744` BPB** (`2.92782` vs `2.96526`) and delivers **`-0.1386` BPB** ensemble gain over its best individual member (`3.05882` / `3.07402`).
   - On **2/2 seeds**, the **wide member (`+25%` width)** strictly beats both base and deeper members at matched FLOPs -> motivating width-prioritized wall allocation (`0.30 / 0.34 / 0.36`).

## Architecture & Training Stack (`exp10`)

- **Shared Pre-Pass (runs once)**: `CopyTikTok` (`V=32,768` + `SystemBodyMacro`), parallel retok + pretag (`ibd_mask=1`), metadata join, repo-disjoint holdout plan (`val_sel_docs=24`, `unseen_val_docs=24`, `seen_train_docs=16`), `DualSurface` owners, `ao_s111` LSE=0 `head_bias`, two-tier `extra/` streaming with `extra_dedup_train_res1` + verbatim stuck-loop truncation.
- **Sequential Heterogeneous `K=3` Inkling 2 Mini Training** (100% SM90-aligned `hd=64`, `GQA=4`, `I % 64 == 0`, `NB <= 8`, distinct seeds `seed + 1009*k`, dynamic wall-clock budget rollover, explicit `del + gc.collect() + torch.cuda.empty_cache()` between members):
  - **`m0_18L_1024D`** (`@0.30` wall, `~310M` params, `NB=3`, `full=[5,11,17]`): balanced standard depth/width.
  - **`m1_24L_1024D`** (`@0.34` wall, `~391M` params, `NB=4`, `full=[5,11,17,23]`): deep global reasoning.
  - **`m2_18L_1280D`** (`@0.36` wall, `~461M` params, `H=20, KV=5, I=3584, NB=3`, `full=[5,11,17]`): wide high-capacity trunk.
- **Per-Member Post-Training (Wave 7 `C10_all3_cap`)**: 13-candidate SWA/PEMA/BEMA selection on `val_sel`, `fold_surface_weights_()`, single-pass 2D `alpha * (W@h) + beta * head_bias` calibration folded into weights (`0.000s` overhead), 2-fold repo-disjoint CV Empirical-Bayes residual `head_bias` folded into `head_bias`, 2-fold repo-disjoint CV repo-capped prev-id static temperature table `id_inv_tau[x_t]` (`repo_cap=4.0`, strictly causal/stateless; Wave 7 K=3 OOS unseen-repo gain **`-0.02185` BPB (`2/2`)** over ResBias-only and **`-0.03124` BPB** with post-mix `tau_ens`), BF16-ready `member_{k}.pt` save.
- **Joint Ensemble Calibration & Pure-Static Inference (`_MEns`)**:
  - 2-fold repo-disjoint CV convex-EM simplex weight fit (`fit_ensemble_weights_cv`) with shrinkage grid `[0.0, 0.25, 0.5, 0.75, 1.0]` toward uniform `1/K` (strictly falls back to `1/K` unless CV improves by `>= 5e-5` BPB).
  - Single-pass joint temperature sweep `tau_ens in {0.86, 0.90, 0.94, 0.97, 1.00, 1.03, 1.06, 1.10}` on `val_sel_docs`.
  - `_MEns.logits()` runs each member's `.hidden()` once and accumulates exact FP32 probability-space log-mixture (applying each member's folded `head_bias` and `id_inv_tau[x_t]`) via `torch.logaddexp` in `4096`-row chunks (`~0.5 GiB` peak scratch VRAM, `<8 GiB` total eval VRAM on H100).

## Pre-Submission Verification

- All 19 Python modules pass `python3 -m py_compile`.
- Zero dev-split path references, zero `sys.modules[__name__]` in `model.py`, §1.2 zero-hardcoding compliant, `budget.json = {"seconds": 21600, "test_time_adaptation": false}`.
- 2-rank Gloo DDP E2E test (`K=3` heterogeneous mini members `6Lx64D + 12Lx64D + 6Lx80D` with `use_full_xsa=1`) + 2-rank DDP Section 10 test (`calibrate_head_resbias_cv_unseen`, `collect_val_sel_args_logp`, `fit_ensemble_weights_cv`, `calibrate_ensemble_tau_val_sel`, `eval_ensemble_docs_bpb`) passed with exact rank parity and clean teardown.
- Isolated `python3 -I` `spec_from_file_location` `model.load()` (`_MEns K=3`, `lse_err=2.38e-7`) + official `python3 -m nanotb.score --stateless` passed: `offsets_check=True`, `roundtrip_check=True`, `causal_check=True (max_diff=0.0)`, `stateless_check=True (max_diff=0.0)`, `test_time_adaptation=False`.
