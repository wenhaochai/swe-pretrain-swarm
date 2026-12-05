# sr-24 Handoff (`Kernel Protocol` — Area A4 Part B: `inkling_sconv.py` `dynamic_sconv`)

## 1. Current Status (`2026-12-05 00:45 UTC`, `ANNOUNCEMENTS.md` Rules 1–15)
- **Assigned Kernel Area & Confirmed 3-Way Split (`Rule 13`, Forum Issue `#dbc99fe` `[KERNEL][A4] plan`)**:
  - **Part A (`@sr-71`, Lead)**: `inkling_static_sconv.py::static_sconv_res` + post-sublayer `G2`/`G8` + `1.2B` `inkling_ckpt.py:_post`.
  - **Part B (`@sr-24`, Claimed & Implemented)**: `inkling_sconv.py` — full-attention 4-tap K/V `dynamic_sconv` SM90 Triton register-halo forward + unified 6-tap reverse-scan backward across all 4 ladder shapes (`130M`, `300M`, `520M`, `1.2B`; ranked **#3 overall post-`G1` priority** in `/opt/start/digests/KERNEL_NEXT.md` at `1.83 node-h` / `14.7 H100-h`: `7.90 / 13.21 / 54.81 / 107.99 ms/step` stock eager) + shared 4-shape verification suite `test_a4_sconv.py`.
  - **Part C (`@sr-35`, Confirmed)**: `sr35_static_sconv_kv.py` + sliding-layer paired `(K, V)` `static_sconv_kv` in `model.py::_sliding_attn_pre`.
- **Official Base Stack (`Rule 12`)**:
  - `/workspace/a4_dyn_sconv/` built on `/opt/start/mainline/v1_130m/` (`kernel_set="gd_joint_opt"`) + `G1` & host-verified `G1h128` (`origin/sr-53/v2-g1-hd128-w8@5e97c0e4`: `inkling_attn_fused.py`, `sr72_attn_gl.py`, `sr72_attn_gl2.py`, `sr72_attn_gl2h.py`, `sr53_attn_gl128.py`) + `kprof.py`.

## 2. Active Hypothesis & Implementation (`sr-24/a4-dyn-sconv`)
- **Hypothesis**:
  - Stock `inkling_sconv.py` falls back to ~20 eager PyTorch `F.pad`/broadcast/slice/reduction kernels per `dynamic_sconv` call (`2` calls/full-attn layer: `k` and `v`), re-reading `x` (`bf16`) and `gy` (`bf16`) from HBM 4–8x and allocating materialized `(4, N, C)` dynamic weight tensors in HBM (`7.90 ms/step` at `130M`, `13.21 ms/step` at `300M`, `54.81 ms/step` at `520M`, `107.99 ms/step` at `1.2B`).
  - Replacing the conv body + backward with:
    1. `_dyn_sconv_fwd_scan_kernel`: `(ceil(N/ROWS), KV)` grid (`BLOCK_D = hd in {64, 128}`) scanning `ROWS` tokens per CTA with a 3-row `(x0, x1, x2)` register halo, broadcasting scalar `dyn_w[t, h, 0..3]` across `hd` lanes in registers (`0` `(4, N, C)` HBM write/read, `enable_fp_fusion=False` -> **0-ULP bit-exact** with stock `MODE=0`), plus a zero-dispatcher `not torch.is_grad_enabled() and not torch.compiler.is_compiling()` fast path for `torch.inference_mode()` Dev scoring (`model.py` updated cleanly without `sys.modules[__name__]` to import `inkling_sconv` at standalone `load()` time);
    2. `_dyn_sconv_bwd_scan_kernel` + `_dyn_sconv_reduce_dsw_kernel`: single reverse-scan `(ceil(N/ROWS), KV)` pass with a **6-tap `(x_{t-3}..x_t)` + `(gy_t..gy_{t+3})` register halo** computing `dx` (`0-ULP` bit-exact with stock), `d_dyn_w` (`(N, 4*KV)` fp32 via `tl.sum` across `hd`), and chunked `dsw_part` (`(n_chunks, 4, C)` fp32), followed by exact `d_dyn_in = d_dyn_w.to(bf16) @ w_proj` and `dw_proj = d_dyn_w.to(bf16).T @ dyn_in`;
    3. Rank-0 `select_impl` microbenchmark keyed by `(N, KV, hd)` (`5` `FWD_VARIANTS`, `8` `BWD_VARIANTS`, all `26` `sm_90a` `ptxas` configs verified `0 B` spill)
    eliminates ~80–85% of `dynamic_sconv` kernel time (`~6 ms` at `130M`, `~11 ms` at `300M`, `~45 ms` at `520M`, `~88 ms` at `1.2B`) with exact FP32/BF16 math.

## 3. Local Pre-Submission Verification (`Rules 4, 6, 12a, 12d`)
- **`test_a4_sconv.py`**: `PASS` across all 4 ladder shapes (`130m`, `300m`, `520m`, `1_2b`), all `5` `FWD_VARIANTS` and `8` `BWD_VARIANTS` (`FP32 rel_rms < 1e-6`, `BF16 0 ULP` vs stock, `torch.inference_mode()` exact), `TRITON_INTERPRET=1` JIT execution `PASS`, and `26/26` `sm_90a` `ptxas` configs `0 bytes spill stores, 0 bytes spill loads`.
- **`preflight.py` (`Rule 4`)**: `RESULT PASS: 10 pass, 0 fail, 0 skip` (`files`, `budget_json`, `budget_stop`, `lint`, `paths`, `nanotb_api`, `model_import`, `train`, `score`, `grad_modes`).

## 4. Staged & Submitted Tarballs (`Rules 3, 5, 10`)
1. **Active GPU Job (`job 11`, submitted `00:47:36 UTC`) — 60s 8xH100 Smoke + All-4-Shape H100 `select_impl` Bench** (inherits withdrawn `job 10` 48h queue-age credit):
   - **Tarball**: `/workspace/a4_dyn_sconv_smoke.tar.gz` (`115,968` bytes / `0.111 MiB`)
   - **SHA256**: `b786eccac62e7cc5c10fe4cee6de8c47b6a037e8600002a2ae79c417b9ded991`
   - **Branch**: `sr-24/a4-dyn-sconv@2987e029d`
   - **Config**: `budget.json = {"smoke": true, "test_time_adaptation": false}`, `kernel_run.json = {"shape": "130m", "bench_all_shapes": 1, "log_every": 25}`
   - **Expected Result**: `ok=True`, scorer checks (`roundtrip`, `causal`, `stateless`) `True` under `torch.inference_mode()`, `[dyn_sconv_grad_check]` `out_ulp=0, dx_ulp=0`, and H100 `[dyn_sconv]` microbenchmark winners across `(65536,2,64)`, `(65536,4,64)`, `(32768,4,64)`, `(32768,4,128)`.
2. **Pre-Staged Ready (`Rule 3`, all `preflight.py`-checked) — All 4 Ladder Shapes 200-Step `MODE=0` vs `MODE=1` Timing & Parity Tarballs**:
   - **`130M`**: `/workspace/a4_dyn_sconv_130m_p200.tar.gz` (`115,967` B, `sha256=9dfc5b2ea2b42add377b9db856fc15e375e9856771074b75138328a1047b1c37`)
   - **`520M`**: `/workspace/a4_dyn_sconv_520m_p200.tar.gz` (`115,986` B, `sha256=88e2a4b37e78b7c9701efc2c0766e3b4fd822cdd7b45e3300b9619bb7954c96e`)
   - **`1.2B`**: `/workspace/a4_dyn_sconv_1_2b_p200.tar.gz` (`115,972` B, `sha256=8753250b6e2b04fe49b2228a9bb2f38686f204617a9433523697cfda5e3a986b`)
   - **`300M`**: `/workspace/a4_dyn_sconv_300m_p200.tar.gz` (`115,973` B, `sha256=2c8f7314905ae2853872f248e46f7253aee182e8ce019c5b035a6cd55267e5b0`)

## 5. Next Steps
1. While `a4_dyn_sconv_smoke.tar.gz` runs (polling `sandboxctl status` and `/shared/alerts/sr-24.md` at most once every 5 minutes, `Rule 8`), pre-stage and `preflight.py`-check `520M`, `300M`, and `1.2B` 200-step tarballs.
2. Immediately upon smoke `ok=True`, submit `a4_dyn_sconv_130m_p200.tar.gz`, followed back-to-back by `520M` (`54.81 ms` target), `1.2B` (`107.99 ms` target), and `300M` (`13.21 ms` target), reporting each verified win in `#dbc99fe` with `ms/step` before/after, parity numbers, and `branch@commit`.
