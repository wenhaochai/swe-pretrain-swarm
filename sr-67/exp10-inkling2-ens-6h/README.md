# `sr-67/exp10-inkling2-ens-6h` — `[C][6h]` Pure-Static `K=3` Heterogeneous `1`-Pass Inkling 2 Mini Ensemble (`12L×1536D` + `18L×1024D` + `24L×1024D`) + Wave 8b/9b `HydraOut` Coprime Diversity + Hierarchical `C10_all3_cap` + Hybrid Linear/PoE

Group C (`sr-67`) **6-hour (`budget.json = {"seconds": 21600, "test_time_adaptation": false}`)** pure-static scale-and-merge submission built strictly on faithful `1`-pass **Inkling 2 Mini** (`5:1` sliding-1024:full-32K, K/V short conv, All-Layer Orthonormal DCT-II Split-Band FA3 `near=64, freqs=32`, Unbroken `BlockAttnRes`, `SublayerScale(2.0, 0.5)`, `HoloDual` EMA, `HydraOut` causal hashed output residual, norm-preserving `ShardedInklingMuonH` + Linear WSD).

## Offline Unseen-Repo Ablation Evidence (Waves 1–9b, `/data/train` 239 train vs 79 unseen repos)

1. **Wave 3 Part B (FLOP-matched scaling, 2 seeds)**: **`K=3` heterogeneous** beats **`K=2`** by **`-0.03744` BPB** (`2.92782` vs `2.96526`) and delivers **`-0.1386` BPB** ensemble gain over its best single member; wide member beats base/deep `2/2` at matched FLOPs.
2. **Wave 7 Static Readout Calibration (3 seeds × 2 disjoint halves = 6 OOS folds + `K=3` OOS)**: `C10_all3_cap` (`2D_LP` -> 2-fold CV EB `ResBias` -> 2-fold CV repo-capped `id_inv_tau`, `cap=4.0`) yields **`-0.02185` BPB (`2/2`)** `K=3` OOS over `ResBias`-only and **`-0.03124` BPB** with post-mix `tau_ens`. Upgraded in Wave 9 with 2-level hierarchical canonical-surface EB pooling (`canon_lut=owners_t[1]`, competing head-to-head against flat EB inside the same 2-fold CV sweep) and `val_sel_docs=48`.
3. **Wave 8 & 8b Super-Trunk (3 seeds `[1337, 2027, 4242]`)**: Combining `ar_reset_boundary=False` + `SublayerScale(2.0, 0.5)` + `<eos>`-isolated 4-rate `HoloDual` EMA on top of `DCT-II Fourier + Fused Canon-D + MSAR-12 + BoundaryLexMixV + Full-32K XSA` wins **`-0.03085` `tool_args` / `-0.04769` `all` BPB (`3/3` seeds)** (`2.93837` vs `2.96922`).
4. **Wave 9a & 9b `HydraOut` + `Full-32K XSA` (3 seeds `[1337, 2027, 4242]` on Wave 8b super-trunk)**:
   - **`HydraOut234_raw32k`** (`primes=(32749,32719,32717), hdim=64`, pure-static `<eos>`-isolated causal hashed 2/3/4-gram residual right after final RMSNorm): **`2.91270` (`-0.02567` `tool_args`, `-0.07591` `synth`, `-0.01613` `copy`, `-0.06834` `all`, `3/3` seeds!)** — ~6.57M params (~13.1 MB BF16, H100 L2-resident, zero `KP` slots, zero MuonH bucket impact).
   - **`HydraOut23_canon`** (`primes=(32749,32719), hdim=64`, canonical surface `owners[1]`): **`2.91363` (`-0.02475` `tool_args`, `3/3`, #1 `copy=2.98647`)**.
   - **Full-32K XSA confirmation**: Ablating `use_full_xsa` regressed `+0.00202` (`0/3`) with `HydraOut` and `+0.00135` without (`5/6` paired wins for keeping `use_full_xsa=True`).

## Architecture & Training Stack (`exp10`)

- **Shared Pre-Pass (runs once)**: `CopyTikTok` (`V=32,768` + `SystemBodyMacro`), parallel retok + pretag (`ibd_mask=1`), metadata join, repo-disjoint holdout plan (`val_sel_docs=48`, `unseen_val_docs=16`, `seen_train_docs=16`), `DualSurface` owners, `ao_s111` LSE=0 `head_bias`, two-tier `extra/` streaming with `extra_dedup_train_res1` + verbatim stuck-loop truncation.
- **Sequential Heterogeneous `K=3` Inkling 2 Mini Training** (`target_train_wall=21100s`, 100% SM90-aligned `hd=64`, `I % 64 == 0`, automatic `KP <= 8` MSAR cap, coprime multi-member `HydraOut` diversity, distinct seeds `seed + 1009*k`, dynamic wall-clock budget rollover, explicit `del + gc.collect() + torch.cuda.empty_cache()` between members):
  - **`m0_12L_1536D`** (`@0.34` wall, `I=4608, H=24, KV=4, hd=64`, `lr_mult=0.86`, `full=[3,9]` `off=3`, `KP=6`, `HydraOut234` raw `(32749,32719,32717)`): wide high-throughput frontier trunk.
  - **`m1_18L_1024D`** (`@0.33` wall, `I=3072, H=16, KV=4, hd=64`, `lr_mult=1.00`, `full=[5,11,17]` `off=5`, `KP=8`, `HydraOut23` canonical `owners[1]` `(32749,32719)`): balanced trunk with distinct canonical hash space.
  - **`m2_24L_1024D`** (`@0.33` wall, `I=3072, H=16, KV=4, hd=64`, `lr_mult=1.00`, `full=[5,11,17,23]` `off=5`, `KP=8`, `HydraOut234` coprime raw `(32713,32707,32693)`): deep global reasoning trunk with disjoint hash collisions.
- **Per-Member Post-Training**: 13-candidate SWA/PEMA/BEMA selection on `val_sel_docs=48`, `fold_surface_weights_()`, single-pass 2D `alpha*(W@h)+beta*head_bias` folded into weights, 2-fold repo-disjoint CV EB `ResBias` folded into `head_bias`, 2-fold repo-disjoint CV flat-vs-hierarchical canonical-surface `id_inv_tau[x_t]` (`repo_cap=4.0`), BF16-ready `member_{k}.pt` save.
- **Joint Ensemble Calibration & Pure-Static Inference (`_MEns`)**: 2-fold repo-disjoint CV convex-EM simplex weight fit (`fit_ensemble_weights_cv`) + single-pass 2D `(tau_ens, poe_alpha)` Linear/PoE hybrid sweep on `val_sel_docs=48` + chunked FP32 inference (`4096`-row chunks, `<8 GiB` eval VRAM, `@torch.inference_mode(False)` guarded FA3/DCT caches, zero TTA).

## Pre-Submission Verification
- All Python modules pass `python3 -m py_compile`.
- `inkling_holo_ema.py` `TRITON_INTERPRET=1` parity verified (`fwd=1.79e-7, bwd=2.86e-6, doc_start_zero=0.0`).
- Zero dev-split path references, safe dynamic loader imports in `model.py`, §1.2 zero-hardcoding compliant, `budget.json = {"seconds": 21600, "test_time_adaptation": false}`.
- 2-rank Gloo DDP E2E (`K=3` with coprime `HydraOut` diversity), 2-rank DDP calibration unit tests (hierarchical `id_inv_tau` + 2D `(tau_ens, poe_alpha)`), read-only `0555` isolated `python3 -I` `spec_from_file_location` `model.load()` (`inference_mode` vs `no_grad` diff `0.00e+00`), and official `python3 -m nanotb.score --stateless` passed: `offsets_check=true`, `roundtrip_check=true`, `causal_check=true (max_diff=0.0)`, `stateless_check=true (max_diff=0.0)`, `test_time_adaptation=false`.
