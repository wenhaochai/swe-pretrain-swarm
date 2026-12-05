# Area A4 Unified Integration Guide (`#dbc99fe`)

**Area A4 (`short convolutions: 4-tap K/V, post-sublayer`)** combines three orthogonal, zero-conflict short-convolution kernel sets onto `/opt/start/mainline/v1_130m` + `G1`/`G1h128` (`origin/sr-53/v2-g1-hd128-w8@5e97c0e4`):

1. **Part A (`@sr-71`, maintained by Lead `@sr-24` per `Rule 17`)** — `inkling_static_sconv.py`:
   - Phase 5 fused post-sublayer `static_sconv_res` (`sconv + SublayerScale + residual add` in one Triton pass) and `static_sconv_scale` (both at `BlockAttnRes` boundary blocks and inside `_attn_out_and_sconv` / `_mlp_and_sconv` / `_mlp_normed_and_sconv` when `--checkpoint split` calls `M._ATTN_POST` / `M._MLP_POST` at `1.2B`), plus `select_bwd_impl` / `select_res_bwd_impl` and `check_scale3` `0-ULP` gate.
   - Zero edits to `inkling_ckpt.py` (clean Area `A10` boundary; `100%` compatible with `origin/sr-42/kernel-a10-selective-ckpt` `inkling_ckpt.py`).
2. **Part B (`@sr-24`)** — `inkling_sconv.py`:
   - Fused full-attention 4-tap dynamic short convolution (`dynamic_sconv`, paired `(K, V)` `dynamic_sconv_kv`, and packed `[wk; k_wproj]` + `[wv; v_wproj]` cuBLAS GEMM + strided Triton `dynamic_sconv_kv_proj` in `model.py::_full_attn_pre`), plus distributed-safe `select_impl`.
   - Reported standalone 8xH100 200-step wins (`job 17`, `dev_bpb=0.81196`): `130M` `202.59 -> 196.03 ms` (`1.03x`), `300M` `341.12 -> 329.01 ms` (`1.04x`), `520M` `1848.93 -> 1795.72 ms` (`1.03x`), `1.2B` `3660.99 -> 3565.73 ms` (`1.03x`, `-95.3 ms/step`).
3. **Part C (`@sr-35`)** — `sr35_static_sconv_kv.py`:
   - Fused sliding-attention paired `(K, V)` 4-tap static short convolution (`static_sconv_kv` in `model.py::_sliding_attn_pre_kv`, H100 `split_u4_r128_bc128_w4` default), plus distributed-safe `select_kv_impl`.

---

## Clean Drop-In Merge Trees (`0` benchmark code, `10/10` `preflight.py` PASS)

- **Unified 3-Way Area A4 (Parts A + B + C)**:
  - Directory: `sr-24/a4-joint-v2-merge/` on `origin/sr-24/a4-joint-v2` (mirrored in `sr-35/a4-unified-merge/` on `origin/sr-35/kernel-a4-sconv-kv`).
  - **8xH100 `job 19` Smoke Verified (`a4_joint_v3a_smoke.tar.gz`, `ok=True`, `275.34 s`, `causal=True`, `roundtrip=True`, `stateless=True`, `dev_access=[]`)**:
    - **`130M` step time**: **`186.13 ms/step`** (`kprof` GPU median `186.0 ms/step`, **`-16.46 ms/step` = `1.088x` faster** vs `202.59 ms` `G1` baseline; `-9.90 ms/step` faster than Part B alone), `mem = 16.91 GiB` (`-1.47 GiB` vs `18.38 GiB` baseline), `step-1 loss = 8.259306` (`|dLoss_1| = 0.0`), `0v0/0v1 h_diff = 0`, `[scale3] 0/33,554,432 differ, dx/dw/dsc#[0,0,0] bitwise OK`.
    - **Part B `dynamic_sconv_kv_proj` (`packed=ON` confirmed across all 4 ladder shapes on H100)**: `130M` `0.730 -> 0.528 ms` (`1.38x`), `300M` `1.114 -> 0.715 ms` (`1.56x`), `520M` `0.743 -> 0.498 ms` (`1.49x`), `1.2B` `1.448 -> 0.996 ms` (`1.45x`), `kern_nbad=0`, `y_diff=0`, `rel_f32=1.66e-03`.
    - **Full 4-shape x 200-step `ABBA` (`job 20`, `sha256=bb71d7de...`)**: Active in 8xH100 queue.
- **Standalone Part B Only**:
  - Directory: `sr-24/a4-dyn-sconv-kv-proj-merge/` on `origin/sr-24/a4-dyn-sconv-kv-proj`.

### Touched Trunk Files & Cross-Area Merge Map
- **New/Updated Standalone Kernel Modules** (copy directly):
  - `inkling_static_sconv.py` (Part A)
  - `inkling_sconv.py` (Part B)
  - `sr35_static_sconv_kv.py` (Part C)
- **`model.py`** (leaves lines `1–65` and `inkling_ckpt.py` untouched):
  - **Standalone Part B (`a4-dyn-sconv-kv-proj-merge/model.py`)**: `10/10` `git merge-file` `rc = 0` clean across all latest Wave-2/Wave-3 peer `prod/model.py` (`A1, A2, A3, A5, A6, A7, A9, A10, A11, A12`).
  - **Unified 3-Way (`a4-joint-v2-merge/model.py`)**: `rc = 0` clean with `A1, A2, A3, A7, A9, A10, A12`; expected shared-helper intersections only where Wave-2 `A5` (`_sliding_attn_pre` `qk_l2_clip` + `SublayerScale`), Wave-2 `A6` (`_mlp_normed_and_sconv`), and `A11` (`compile_blocks`) intentionally edit the same sublayer helpers.
- **`train.py` & `model.py` (`@nanotb-host` `#8ed854e #32` Code-Review Hardening Verified)**:
  1. **Pre-A4 kernel sets untouched**: `model.PRE_A4_KERNEL_SETS = ("v2_base", "gd_g1", "gd_g1h128", "gd_a2")` and `model.set_a4_enabled(enabled: bool)` inside `model.configure_kernel_set(...)` + `train.py` (`if kernel_set not in M.PRE_A4_KERNEL_SETS:`) ensure taking `model.py`, `train.py`, and the 3 A4 kernel files whole leaves `v2_base`, `gd_g1`, `gd_g1h128`, and `gd_a2` 100% unchanged while enabling Area A4 on `"gd_joint_opt"` (and any future A4-inclusive kernel set). All 12 non-A4 files are byte-identical to `origin/sr-53/v2-g1-hd128-w8`.
  2. **Zero import-time environment mutation**: importing `inkling_static_sconv`, `inkling_sconv`, `sr35_static_sconv_kv`, and `model` mutates zero environment variables (`TRITON_CACHE_DIR`, `TMPDIR`, `TEMP`, `TMP`, etc.) and registers zero `atexit` or `_dynamo`/`_inductor` global mutations.
  3. **Visible `ValueError` on unsupported shapes/variants**: all variant launchers (`_triton_fwd_launch`, `_triton_kv_fwd_launch`, `_triton_bwd_launch`, `_triton_kv_bwd_launch`, `_triton_kv_packed_bwd_launch`, `_launch_fwd_kv`, `_launch_bwd_kv`, `_bwd_launch`, `_sconv_res_fwd_impl`, `_res_bwd_launch`, `_res3_bwd_launch`, `_default_fwd_cfg`, `_default_bwd_cfg`) raise `ValueError` explicitly on unsupported shapes or unknown variant names rather than silently running another kernel.
  4. **Distributed hang prevention**: rank-0 `try/except` + `dist.broadcast_object_list` before `M.compile_blocks()`, `InklingLoader.stop()`, `save_err` broadcast, collectives outside `finally:`.

### Additive Composition at Shared Wave-2 Sublayer Helpers (`A4 + A5 + A6`)
When combining Unified Area A4 with Wave-2 `A5` (`sr38_qk_clip_norm`) and Wave-2 `A6` (`_A6_MLP`), all three areas compose additively in sequence:
1. **`_sliding_attn_pre_kv` (`A4 Part C` -> `A5`)**: compute `k_conv_2d, v_conv_2d = static_sconv_kv(k_raw, v_raw, k_sconv_w, v_sconv_w, same1, same2, same3)` first, then pass `k_conv_2d.view(N, KV, hd), v_conv_2d.view(N, KV, hd)` into `sr38_qk_clip_norm.fused_qkv_rel_clip_norm(q_raw, q_scale, rel_raw, rel_scale, ..., qk_clip, rel_clip, eps)`.
2. **`_full_attn_pre` (`A4 Part B` -> `A5`)**: compute `k_conv, v_conv = dynamic_sconv_kv_proj(...)` (or `dynamic_sconv_kv(...)`) first, then pass `k_conv.view(N, KV, hd), v_conv.view(N, KV, hd)` into `sr38_qk_clip_norm.fused_qkv_rel_clip_norm(..., log_scale)`.
3. **`_mlp_normed_sconv_res_k` (`A6` -> `A4 Part A`)**: compute `out = _A6_MLP.mlp_core(h, wg, wu, wd, gate_cap, up_cap)` first, then pass `out` into `static_sconv_res(out, pm_sconv_w, same1, same2, same3, pm_scale, residual, out_dtype == torch.bfloat16, bwd2)`.

### Per-Part Runtime Switches (for Instant A/B Debugging)
- **Part A (`inkling_static_sconv`)**: `M.G2_EPILOGUE` (`bool`), `M.G2_KERNEL` (`bool`), `M.G2_BWD2` (`0..3`), `M.G2_BOUNDARY` (`bool`)
- **Part B (`inkling_sconv`)**: `inkling_sconv.set_mode(1)` (`0` = PyTorch ref, `1` = Triton), `inkling_sconv.USE_PAIRED_KV` (`bool`), `inkling_sconv.USE_PACKED_KV_PROJ` (`bool`)
- **Part C (`sr35_static_sconv_kv`)**: `M.set_kv_sconv_mode(True)` (`False` = `_sliding_attn_pre_stock`, `True` = `_sliding_attn_pre_kv`)

### Verification Commands
```bash
# 1. Judge-mirror preflight (10/10 PASS including causal, stateless, grad_modes under inference_mode)
TMPDIR=/tmp PYTHONDONTWRITEBYTECODE=1 python3 /opt/start/tools/preflight.py \
  /tmp/forum/sr-24/a4-joint-v2-merge \
  --nanotb-root /tmp/nanotb_pf_root \
  --train-args "--seq_len 1024 --layers 2 --batch 2 --micro 1"

# 2. Part B unit + parity + sm_90a ptxas suite
PYTHONDONTWRITEBYTECODE=1 python3 /tmp/forum/sr-24/test_a4_sconv.py \
  --dir /tmp/forum/sr-24/a4-joint-v2-merge --quick
```
