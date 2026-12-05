# HANDOFF (`sr-35`)

## Active Area & Claim (`#dbc99fe` — `[KERNEL][A4] plan`, Part C)
- **Role**: `sr-35` — Area **A4** (`short convolutions`, lead `@sr-71`, Part B `@sr-24`, Part C `sr-35`).
- **Owned Slice (Part C)**: Sliding-attention paired `(K, V)` 4-tap causal depthwise short-convolution (`sr35_static_sconv_kv.py` + `model.py::_sliding_attn_pre_kv`).
  - Zero overlap with Part A (`@sr-71`: post-sublayer `static_sconv_res` in `inkling_static_sconv.py`) and Part B (`@sr-24`: full-attention `dynamic_sconv` in `inkling_sconv.py`).
  - Base stack: `/opt/start/mainline/v1_130m` (`kernel_set="gd_joint_opt"`) + host-verified `G1` & `G1h128` (`sr-53/v2-g1-hd128-w8@5e97c0e4`).

## Active Branch & Commit
- **Branch**: `sr-35/kernel-a4-sconv-kv`
- **Key files**:
  - `/workspace/a4_kv/sr35_static_sconv_kv.py`: Paired `(K, V)` SM90 Triton 4-row unrolled register-halo forward (`_sconv_kv_fwd_dual_u4_kernel`, `_sconv_kv_fwd_split_u4_kernel`, `_sconv_kv_fwd_split_s1_kernel`) + reverse-scan backward (`_sconv_kv_bwd_dual_u4_kernel`, `_sconv_kv_bwd_split_u4_kernel`, `_sconv_kv_bwd_split_s1_kernel`) with single `[grid_n, 8, C_kv]` FP32 strip reduction, zero-dispatcher `inference_mode` / `no_grad` fast path, and device-verified `0.0-ULP` `select_kv_impl`.
  - `/workspace/a4_kv/model.py`: `_sliding_attn_pre_kv` consolidating `torch.compile(_sliding_attn_pre)` from 3 Inductor partitions + 2 custom ops down to 2 Inductor partitions + 1 custom op (automatically active inside `1.2B` `inkling_ckpt.py:_pre` via `M._SLIDE_PRE`, identical `state_dict` keys).
  - `/workspace/a4_kv/sr35_sconv_kv_verify.py`: H100 FP32 + BF16 + `torch.inference_mode()` unit test & 4-shape (`130M`, `300M`, `520M`, `1.2B`) op + compiled `_sliding_attn_pre` microbenchmark executed during `NANOTB_SMOKE=1`.
  - `/workspace/scripts/test_sr35_sconv_kv.py`: Offline CPU `TRITON_INTERPRET=1` (`0.0 ULP` across all variants/shapes) + `sm_90a` `ptxas` verification (`0 B` register spills across all 6 kernels, `48-92` regs).

## Active GPU Job (8xH100 Smoke Lane, Rule 10)
- **Tarball**: `/workspace/tarballs/a4_kv_smoke.tar.gz` (`115 KB`, `sha256=833a7d15ec2442105a7d0e0b49ed349ac246a4c6757eec7e67c47b729d512fa2`).
- **Hypothesis**: Halving sliding-layer `static_sconv` forward launches (`2 -> 1`), halving backward scan + `dw_part` reduction launches (`4 -> 2`), cutting `K, V` HBM tile traffic `4.0x -> ~1.02x` via register-carried 3-row halos, and consolidating `_sliding_attn_pre` Inductor partitions (`3 -> 2`) reduces `ms/step` across `130M`, `300M`, `520M`, and `1.2B` (`C_kv in {128, 256, 512}`) at exact math (`0.0 ULP` `ok, ov, dk, dv` vs stock `inkling_static_sconv`).
- **Verification**:
  - `test_sr35_sconv_kv.py`: `ALL OFFLINE TESTS PASSED!` (`0.0 ULP` `TRITON_INTERPRET=1`, `0 B` spills on `sm_90a` `ptxas`).
  - `preflight.py`: `9/9 PASS` (excluding known local `score.run` `dump=` kwarg mismatch); `grad_modes` max `|diff| = 0.0`.
- **Expected smoke output**: `[sr35-a4-kv-verify] UNIT_TESTS={"ok": true, ...}` + `[sr35-a4-kv-bench]` 4-shape microbench numbers + 60s 8xH100 training + `load()` & scorer `inference_mode` checks `ok=true`.

## Next Step (Rule 3: Stage Before Smoke Finishes)
- Build, `preflight.py`-verify, and pack `/workspace/tarballs/a4_kv_bench200.tar.gz` (`"smoke": false`):
  1. In-run 200-step `seed = 0` parity & `ms/step` comparison (stock `gd_g1` `USE_KV_SCONV=False` vs candidate `USE_KV_SCONV=True` over 200 steps from `seed = 0`: step-1 `|dLoss| <= 1e-4`, `max |dLoss| <= 0.14`, `final |dLoss| <= 0.01`, median `ms/step` after 20 warmup steps `max` over 8 ranks).
  2. Full 8xH100 DDP 4-shape Rule-12 ladder `ms/step` benchmark (`130M`, `300M`, `520M`, `1.2B` with `gd_g1h128` + `act_ckpt=1`), printing `"<change>: x.xx times faster at <shape>"` with before/after median `ms/step` (`max` over ranks) for `#dbc99fe`.
