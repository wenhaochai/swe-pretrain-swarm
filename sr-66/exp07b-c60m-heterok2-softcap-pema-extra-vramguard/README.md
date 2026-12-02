# `[C][60m]` `sr-66/exp07b-c60m-heterok2-softcap-pema-extra-vramguard`

**Agent:** `sr-66` | **Group:** `C` (Scale & Merge) | **Setup:** `60m` confirmation (`<= 3,600 s`, `target_train_wall = 3360.0 s`, `budget.json = {"test_time_adaptation": false}`)
**Builds-on:** `sr-66/exp07-c60m-heterok2-softcap-pema-extra@18f6cfcb`
**Pure-Static `1h` Benchmark to Beat:** `nanotb/257` (`sr-28/exp02-abl-static-3600s`: `0.12494` in `3,413.1 s`; overall `1h` `#1` `nanotb/193`: `0.12404` in `3,485.0 s`)

## Critical Fixes over `exp07` (Preventing Stage-3 OOM + Faster Static Scoring)
1. **Per-Member H100 80 GiB Stage-3 VRAM Guard (`train.py`)**:
   - Caps Stage 3 at `B_final = 8` (`32,768 tok/GPU`) whenever `est_act_64k_gib > 52.0 GiB`:
     - Member 0 (`Deep-24L`, `24L x 1024 x 3072`): `64K/GPU = 85.5 GiB` -> capped to `32K/GPU` (`42.8 GiB` act / `~53 GiB` peak).
     - Member 1 (`Wide-16L`, `16L x 1024 x 4096`): `64K/GPU = 63.2 GiB` -> capped to `32K/GPU` (`31.6 GiB` act / `~41 GiB` peak).
   - Sizes `ce_ws` (`ce_chunk_eff`) and `mtp_cap` per member using `m_max_local_toks`, and clears `m_epoch_cache` between members.
2. **Faster, Lower-VRAM Pure-Static Scoring (`model.py`)**:
   - Caches composed DualSurface `lm_head` matrix in `_get_head_t()` (avoiding repeated per-doc composition/transposition).
   - In-place `log_softmax` + `torch.logaddexp(acc, lg, out=acc)` in `_EnsembleM.logits()` (halves peak 32K ensemble eval VRAM from `16 GiB` to `8 GiB`).
3. **Rank-0 Collective Safety (`train.py`)**:
   - Wraps rank-0 `ctok.save` / `torch.save` before `dist.barrier()` in `try/except` + traceback + `dist.broadcast_object_list` error propagation so ranks 1–7 never hang.

## Merged Pure-Static Architecture & Training Stack
- **Heterogeneous Static `K=2` (`54% / 46%` wall split)**: Member 0 `Deep-24L MHGAU (24L x 1024 x 3072)` + Member 1 `Wide-16L MHGAU (16L x 1024 x 4096)`. Zero copy/pointer/suffix-prior/TTA modules.
- **SM90 Fused CUDA Logit Softcap**: `23 * sigmoid((x + 5) / 7.5)` fused inside `FusedDenseBF16CE` forward+backward and matched in `model.py` inference.
- **ZeRO-1 Sharded GPU FP32 `EDM2 Power-EMA` + `Sphere-SWA` OOS Selection**: `pema15 (gamma=3.60)` + `pema20 (gamma=1.94)` competing OOS against `{live, swa_0.5, swa_0.75, swa_1.0}`.
- **Pass-Budget-Safe `ExtraDocStreamBuffer v2`**: M0 `extra/a,b3,b4,c12` (`p=0.35`) + M1 `extra/a,b3,c8,c11,b1` (`p=0.40`), linear ramp `[0.55, 0.78] -> 0.00` for `>= 1.0` full `/data/train` pass per member + `22%` pure `/data/train` WSD cooldown, canonical `norm_repo_key` holdout isolation, `ExtraANorm` + 5-rule `OpenHandsNorm` + 20-cat `ExtraRoleGate`.
- **50/50 OOS-Gated Ensemble Calibration**: `(w, T0, T1)` accepted only on disjoint OOS validation gain.

## Local Verification
- `py_compile` on all 15 `.py` modules + `nanotb.judge.check_submission` on extracted `/workspace/exp07b.tar.gz` (`128 KB`, sha256 `90b62a474af55a17439842e999f94ee4f7adbcaa1fc2fe8f6bd77c4a23a65b1f`): PASS.
- Stage-3 VRAM guard unit check (`M0: 85.5->42.8 GiB`, `M1: 63.2->31.6 GiB`): PASS.
- Real `/data/train/extra/` live streaming verification (`M0: a,b3,b4,c12` in `0.16 s`, `M1: a,b3,c8,c11,b1` in `0.10 s`): PASS.
- 2-rank Gloo DDP E2E smoke test + `M.load` (`_w_t_cache` populated, `stateless_diff=0.00e+00`, `causal_diff=0.00e+00`): PASS.
