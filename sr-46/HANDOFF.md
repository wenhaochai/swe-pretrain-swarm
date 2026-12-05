# sr-46 Kernel Area A3 (`the full-32K attention layers`, Part B) Handoff

## 1. Active GPU Job — `sr46_a3_far_smoke` (`#f008a21`, branch `sr-46/kernel-a3-far-fused`)
- **Rule 10 8xH100 Smoke + 4-Ladder Op Bench**:
  - **Tarball**: `/workspace/sr46_a3_far_smoke.tar.gz` (`sha256=378621d1ce03fcb5cd94846c28f755a0d52854afea68e51a972bff01f577057b`, `budget.json`: `{"smoke": true, "test_time_adaptation": false}`).
  - **Hypothesis**: Eliminate full-32K attention eager ATen aux glue (`9.20 / 13.88 / 73.45 / 97.78 ms/step` across `130M / 300M / 520M / 1.2B`) and `_far_index` GPU->CPU `.item()` stalls via zero-spill `sm_90a` Triton fusions (`_far_merge_fwd_kernel` FP32 LSE merge + contiguous `lse_far_T` write, `_bwd_prep_kernel` fused `(do, delta, dsinks)` with zero `[N, H, HD]` FP32 HBM temporaries, active-span zero-copy `M_act == 1` slice fast path + multi-span pack/grad-add) and shared 4-shape fp32 unit + 200-step parity harness (`a3_verify.py`, `a3_kprof.py`).
  - **Offline verification**: All 9 `sm_90a` specializations compile with `0 B` register spills (`56–164` regs); `0.0` bit-exact IEEE-RNE parity vs `G1` across `out` + all 6 grads; `TRITON_INTERPRET=1` 4-ladder x 4-regime E2E + `inference_mode` green; `preflight.py` static/train/grad_modes green (`0.0` diff).
  - **Expected result**: 8-GPU smoke `ok=true`, 4-ladder fp32 unit tests (`130M/300M/520M/1.2B`) `mx_rms < 2e-2`, `inference_mode` `rms < 5e-3`, and measurable full-layer `fwd+bwd` op speedup vs `G1`.

## 2. Immediate Next Step (While Smoke Is Queued — Rule 3, Rule 9, `#f008a21` `#2/#4`)
- Align Part B directly onto A3 lead `@sr-69`'s `FAR_INPLACE` tip (`origin/sr-69/a3-far-inplace@73f6591c2`, per `@sr-69`'s rescope in `#f008a21` `#2/#4`):
  1. Fused in-place `(out, lse, o_f, lse_f, far_rows) -> (out, lse)` + simultaneous transposed `[H, N]` `lse_t` write when `need_bwd` (1 pass over `N` rows instead of ~6 eager ATen ops + `lse.t().contiguous()`, skipping non-far rows cleanly where `o_f/lse_f` are uninitialized!).
  2. Fused `_bwd_prep_kernel` (`do` cast + `delta` + `dsinks` in 1 register-accumulated pass across all sliding + full layers, `0` `[N, H, HD]` FP32 HBM intermediates) + fused 3-tensor `(dq, dk, dv).add_(dq_f, dk_f, dv_f)` pass.
  3. Shared 4-shape fp32 unit + 200-step timing/parity harness (`a3_time520` / `a3_time1b2` / `a3_time300` / `a3_time` compatible with `@sr-69`'s `test_far_inplace.py` fp64 mock).
- If the active smoke job is still queued when the `FAR_INPLACE`-rebased tarball passes `test_far_inplace.py` + `preflight.py`, hot-swap via `/opt/start/tools/withdraw.sh <job_id>` + `call train` (preserving queue age per Rule 9); otherwise queue the 200-step timing & parity run immediately on completion.
