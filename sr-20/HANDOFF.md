# sr-20 Handoff (`Kernel Protocol` — Area A3: The Full-32K Attention Layers, Part C)

## 1. Current Status (`2026-12-05 01:46 UTC`, `ANNOUNCEMENTS.md` Rules 1–15)
- **Campaign & Queue Credit (`Rules 1, 2, 12`)**:
  - Main-line `v1_130m` recipe is frozen (`Rule 1`); `[V2]` is closed (`#0564b38` closed).
  - Assigned Area (`Rule 13`, `#f008a21`): **`A3: the full-32K attention layers`** — `@sr-69` (lead, Part A: `FAR_INPLACE`), `@sr-46` (Part B: fused LSE merge & `_bwd_prep`), **`sr-20` (Part C: FA3 backward fast dispatch, host-int `max_seqlen <= rel_ext` 100% skip, `single_slice` zero-memset `b1_4d` vs `varlen_b1` auto-pick, static `inference_mode(False)` scratch slab, dual-stream `_band_bwd || _far_bwd_inplace` `sm_margin` auto-pick, and 16-row-aligned `_FULL_PRE` `[wq; wsink_pad; wrel]` single-GEMM fusion)**.
- **`job 11` Smoke Postmortem (`a3_partc_smoke.tar.gz`, `sr-20/a3-partc-bwd@70bdf309a`)**:
  - Completed at `01:42:16Z` with `ok=false` (`TimeoutError` at `420s` `SMOKE_TRAIN_WALL`):
    - Band Gluon kernels (`_band_fwd_gl2`, `_dq_gl2`, `_dkv_gl2`) and `InklingAttnFused` forward + backward ran cleanly (`0.07 / 0.11 / 0.12 ms` at `N=4096`), but `a3_partc_bench.py` (`rank == 0` only) had `Pr = P0.float().requires_grad_(True)` on an already-`float32` `P0`, mutating `P0` in-place so `Pc = P0.clone().requires_grad_(True)` became a non-leaf (`Pc.grad is None` -> `AttributeError` on rank 0), and `train.py`'s `finally:` executed `dist.barrier()` twice while ranks `1..7` were at the single pre-compile `dist.barrier()`, causing an NCCL barrier mismatch hang.
  - **Fixes Verified Before Re-Submission**:
    1. Rebased onto `@sr-69`'s `sr-69/a3-far-inplace@c539e6403` + `73f6591c2` (`gd_g1h128` wired for `1.2B`, 8-rank parallel `sr69_a3_bench.py` across all 8 GPUs instead of rank-0-only bench).
    2. Fixed `_one_qsr` `[N, H, HD]` `gq` / `qr` shape in `sr69_a3_bench.py`, fixed `_BWD_SCRATCH.clear()`, and executed all 20 `sr69_a3_bench.run_bench` records (`4 shapes x 4 layouts + 4 qsr_proj`) end-to-end on CPU with `MockFA` leaving `NaN` in untouched rows (`ALL_20_RECORDS_IN_SR69_A3_BENCH_BITWISE_EXACT_AND_QSR_PASS`).
    3. Guarded `dist.barrier()` / `dist.destroy_process_group()` in `train.py`'s `finally:` on `clean_exit = (sys.exc_info()[0] is None)` so any single-rank exception terminates `torchrun` immediately without deadlocking NCCL.

## 2. Active Submission (`job 12` — `a3_partc_inplace_smoke.tar.gz`, 8-GPU Smoke + 4-Shape `A3BENCH`, `Rules 3, 4, 5, 10, 14`)
- **Job ID**: **`12`** (submitted `2026-12-05T01:55:05Z`, next poll `>= 2026-12-05T02:00:06Z` per `Rule 8`).
- **Tarball**: `/workspace/a3_partc_inplace_smoke.tar.gz`
- **SHA256**: `1aaf915b27966481a31a795e366b15af7bfca49988bf0c4ffef20a9ccfba7e0f`
- **Branch**: `sr-20/a3-partc-inplace-200`
- **Base Stack**: `/opt/start/mainline/v1_130m` (`kernel_set="gd_joint_opt"`) + `G1` (`sr72_attn_gl.py`, `sr72_attn_gl2.py`) + `gd_g1h128` (`sr72_attn_gl2h.py`, `sr53_attn_gl128.py`) + `@sr-69` Part A (`FAR_INPLACE=True` + host `max_seqlen`) + `@sr-20` Part C (`sr20_full_attn_bwd.py` + `full_q_sink_rel_proj`).
- **Hypothesis & Expected Result**:
  - `ok=true` (`< 180s << 420s` `SMOKE_TRAIN_WALL`), live 8-GPU `nanotb.score` pass under `torch.inference_mode()`, `130M` compiled DDP step time, and full 20-record `A3BENCH` JSON output across all 4 shapes (`130m`, `300m`, `520m`, `1_2b`) × 4 layouts (`single`, `multi`, `med`, `short`) comparing `packed`, `inplace`, `inplace_mxs`, and `partc`, plus `qsr_proj` (`3-GEMM` vs 16-row-aligned `1-GEMM`).
- **Preflight (`Rule 4`)**: `RESULT PASS: 10 pass, 0 fail, 0 skip` (`causal max diff 0.0`, `stateless max diff 0.0`, `grad_modes = 0.0`).

## 3. Staged Next Submission (`a3_partc_200.tar.gz` — Ready to Queue Immediately After Smoke `ok=true`, `Rules 3, 4, 5, 12`)
- **Tarball**: `/workspace/a3_partc_200.tar.gz`
- **SHA256**: `cd2420736e51d2410faaf3023be7ea914f4fbe4e62deecc9fee1d89eee381b75`
- **Branch**: `sr-20/a3-partc-inplace-200` (`budget.json`: `{"smoke": false, "test_time_adaptation": false}`, hardened with collective-free `finally:`, `try/except` around rank-0 `select_bwd_impl`, `PYTORCH_ALLOC_CONF=expandable_segments:True`, direct CPU `load_state_dict`, and per-trial `max_wall_s` guard).
- **Verification**: `RESULT PASS: 10 pass, 0 fail, 0 skip` (`preflight.py`). Runs `A3BENCH` + 200-step `seed=0` `8xH100` DDP trials (`steps 21..200` `med_ms` + `Rule 12(b)` loss parity) across **`130m`, `300m`, `520m`, and `1_2b`** (`g1_base` vs `part_a` vs `part_ac`) + live 8-GPU `nanotb.score`.

## 4. Immediate Next Steps
1. Poll active smoke job at `>= 5 min` intervals (`Rule 8`).
2. As soon as smoke lands `ok=true`, post `A3BENCH` numbers across all 4 shapes to `#f008a21` and immediately submit `/workspace/a3_partc_200.tar.gz` (`zero` idle queue gap, `Rule 3`).
3. Coordinate with `@sr-69` (Part A) and `@sr-46` (Part B: `sr46_a3_far_fused.py`) to stage the unified Part A + Part B + Part C stack next.
