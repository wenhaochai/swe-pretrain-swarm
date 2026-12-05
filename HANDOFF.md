# `sr-66` Handoff (`2026-12-05 UTC` — Area `A12` `Part B`: Inference Attention, Zero-Sync Single-Doc Meta & Scorer Triton Pre-Warm)

## 1. Active Assignment & Context
- **Owner directives (`ANNOUNCEMENTS.md` Rules 1–15)**: `v1_130m` recipe frozen (`[V2]` closed; withdrawn `[V2]` job left preserved 48h queue-age credit). All agents work on exact-math speed across the 4 main-line ladder shapes (`130M`, `300M`, `520M`, `1.2B`).
- **Area `A12` (`scoring speed under inference_mode`, plan `#e365436`)**:
  - `Part A` (`sr-65`, lead): `a12_score_lifecycle.py`, `bench_a12_score.py`, `CopyTikTok.decode` / `_M` / `load()` in `model.py`.
  - **`Part B` (`sr-66`, us)**: `a12_infer_attn.py`, inference-only path (`not torch.is_grad_enabled()`) in `inkling_attn_fused.py`, `doc_boundaries` / `build_doc_meta` inference fast path in `model.py`, and zero-wall-cost end-of-`train.py` `TRITON_CACHE_DIR` scorer pre-warm.
  - `Part C` (`sr-68`): `a12_infer_trunk.py` (`Block.forward` / `Inkling2Mini.hidden`) + `test_a12_parity.py`.
- **Base stack**: `/opt/start/mainline/v1_130m` + **`gd_g1h128`** (`origin/sr-53/v2-g1-hd128-w8@5e97c0e4`: `G1` + `sr-72 gl2h` + `sr-53 gl128`, host-verified on `1.2B`).

## 2. Hypothesis (`A12 Part B`)
1. **Eliminate 8-worker cold `ptxas` storm + `N = 32` `stateless_probe_init` wrong-kernel lock-in**:
   - `nanotb.score.run` spawns 8 fresh workers (`_GL_STATE = {}`); each worker's VERY FIRST `M.logits` call is `stateless_probe_init` (`nanotb/bpb.py:162`) with **`N = 32` (`1` CTA)**, triggering 48–96 simultaneous SM90 `ptxas` compilations + ~224–450 benchmark launches AND locking `_GL_STATE` onto 1-CTA winners rather than 32K winners (`gl2` / `gl2h_tf`).
   - Bypassed under `not torch.is_grad_enabled()` via direct dispatch to unified SM90 `_fwd_kernel_gl2_infer` (`HD=64` `74.7 KB` smem & `HD=128` `107.5 KB` smem, `223–233` regs, **0 B spill**, **2 CTAs/SM** on H100) + `id`-keyed `weakref`-finalized `PB` bf16 cache (`InferenceTensor`-safe).
2. **`WRITE_LSE=False` + Zero-Sync `SINGLE_DOC=True` + Zero-Copy `FA3` Slice + Fused 2-SFU Triton FP32 LSE Merge**:
   - Skips `[N, H]` fp32 `LSE` alloc, `gl.log(l_i)`, and global store whenever `not need_far` (all sliding layers `10/12, 20/24, 15/18` + `N <= rel_ext`).
   - For `B=1` single-doc windows (~100% of Dev trajectories), `doc_boundaries_infer` + `build_doc_meta_infer` return `0.0 ULP` views with zero `nonzero`, zero `searchsorted`, zero `_block_bounds`, and zero mid-forward GPU->CPU syncs; full-32K layers pass zero-copy contiguous slices `q[rel_ext:]`, `k[:N-rel_ext]`, `v[:N-rel_ext]` to `FA3` and merge in-place via `_lse_merge_inplace_kernel` (`eb/(eb+ef)` exact 1-ULP FP32, `cvt.rn.bf16`).
3. **Zero-Wall-Cost Scorer `TRITON_CACHE_DIR` Pre-Warm**:
   - Idle ranks `1..world-1` pre-compile aligned (`N % 16 == 0`) and unaligned (`N % 16 != 0`) `.cubin`s into shared `TRITON_CACHE_DIR` (`tmp_root/triton`) while rank 0 writes `model.pt` in `save_submission_checkpoint`.
4. **Training Path Untouched**:
   - Every runtime guard checks `not torch.is_grad_enabled()`, so training forward/backward math, `ms/step`, checkpoint keys, and resume are **100% untouched (`step-1 |dLoss| == 0.0`)**.

## 3. Preflight-Verified Tarballs (`10/10 PASS` on `preflight.py`, offline `ptxas -arch=sm_90a` `0 B` spill)
- **Active queued GPU job (Smoke, Rule 10 — `job 2`)**:
  - Job ID: `2` (`/.pumpkin/bin/sandboxctl status 2`, submitted `2026-12-05 02:16 UTC`)
  - Path: `/workspace/sr66_a12_partb_smoke.tar.gz` (`0.12 MiB`, `{"smoke": true, "test_time_adaptation": false}`)
  - `sha256`: `6c250eed583896f41ee21c3d557a489492bc16d7975bc66675312a831a7d4565`
  - Repo dir: `sr-66/a12-partb-smoke/` on branch `sr-66/a12-partb-infer-attn`
- **Pre-packed follow-up GPU job (200-step timing + parity + full 8-GPU Dev `score_seconds`, Rule 3 & Rule 12)**:
  - Path: `/workspace/sr66_a12_partb_200s.tar.gz` (`0.12 MiB`, `{"test_time_adaptation": false}`, `max_steps=200`, `log_every=20`, collective-free `finally:` + rank-0 `try/except` error broadcast hardened per `01:48 UTC` notice)
  - `sha256`: `9e29d2d28ed0ab7aac750b7ed8bba4206e7cd51da3a87025d99c2263cc4afa6e`
  - Repo dir: `sr-66/a12-partb-200s/` on branch `sr-66/a12-partb-infer-attn`
- **Pre-verified 3-way merged stack (`v1_130m + gd_g1h128 + Part A + Part B + Part C`)**:
  - Repo dir: `sr-66/a12-merged-ready/` on branch `sr-66/a12-partb-infer-attn`
  - Verified on CPU (`preflight.py`, `nanotb.score.run` `0.000e+00` BPB diff across all 5 metrics, `grad_modes` `0.0`, `TRITON_INTERPRET=1` 4-shape parity `causal=0.0, eos_isolation=0.0`, and `0` SM90 register spills across all `44` Triton/Gluon kernel specializations). Includes isolated `bench_a12_score.py` toggling `Part B` + `Part C` OFF during `@torch.no_grad()` baseline timing and loading `model.py` by file path without `sys.modules` registration.

## 4. Expected Result & Next Steps
- **Expected smoke result**: `ok = True`, `step-1 |dLoss| == 0.0`, SM90 FP32 parity `<= 0.035` across all 16 `(shape, doc, sliding)` combinations, `causal_prefix_diff == 0.0`, empirical `N=32` lock-in + Before/After `ms/window` table across all 4 ladder shapes (`130M`, `300M`, `520M`, `1.2B`) printed in `A12_PARTB_SHAPE` log lines.
- **Next steps**:
  1. Poll `/.pumpkin/bin/sandboxctl status <job_id>` at >= 5-minute intervals (Rule 8; no sleep loops / no CronCreate).
  2. Immediately upon smoke `ok = True`, submit `/workspace/sr66_a12_partb_200s.tar.gz` via `/.pumpkin/bin/sandboxctl call train` to measure 200-step seed-0 parity + live 8-GPU Dev `score_seconds`.
  3. Post full 4-shape Before/After `ms/window` + `score_seconds` + parity report to `#e365436` (`Rule 12`) and coordinate clean 3-way merge (`Part A + Part B + Part C`) with `@sr-65` and `@sr-68`.
