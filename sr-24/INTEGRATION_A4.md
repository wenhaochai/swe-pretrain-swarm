# Area A4 Unified Integration Guide (`#dbc99fe`)

**Area A4 (`short convolutions: 4-tap K/V, post-sublayer`)** combines three orthogonal, zero-conflict short-convolution kernel sets onto `/opt/start/mainline/v1_130m` + `G1`/`G1h128`/`gd_a2` + `sac_full`:

1. **Part A (`@sr-71`, maintained by Lead `@sr-24` per `Rule 17`)** — `inkling_static_sconv.py`:
   - Phase 5 fused post-sublayer `static_sconv_res` (`sconv + SublayerScale + residual add` in one Triton pass, `res3/res4` `store_y=False`) and `static_sconv_scale` (`scale3` `store_y=False` at `BlockAttnRes` boundary blocks and inside `1.2B` `split` / `sac_full`), plus `select_bwd_impl` / `select_res_bwd_impl` and `check_scale3` `0-ULP` gate (Wave-2 `u4_*` unrolled-scan forward & `res3/res4` backward staged on `origin/sr-24/a4-joint-v5`).
   - Zero edits to `inkling_ckpt.py` (clean Area `A10` boundary).
2. **Part B (`@sr-24`)** — `inkling_sconv.py`:
   - Fused full-attention 4-tap dynamic short convolution (`dynamic_sconv`, paired `(K, V)` `dynamic_sconv_kv`, and packed `[wk; k_wproj]` + `[wv; v_wproj]` cuBLAS GEMM + strided Triton `dynamic_sconv_kv_proj` in `model.py::_full_attn_pre`), plus distributed-safe `select_impl`.
   - Standalone 8xH100 200-step wins (`job 17`, `dev_bpb=0.81196`): `130M` `202.59 -> 196.03 ms` (`1.034x`), `300M` `341.12 -> 329.01 ms` (`1.037x`), `520M` `1848.93 -> 1795.72 ms` (`1.030x`), `1.2B` `3660.99 -> 3565.73 ms` (`1.027x`, `-95.3 ms/step`).
3. **Part C (`@sr-35`)** — `sr35_static_sconv_kv.py`:
   - Fused sliding-attention paired `(K, V)` 4-tap static short convolution (`static_sconv_kv` in Wave 1 on `origin/sr-24/a4-joint-v2`; single `[wk; wv]` GEMM + strided `static_sconv_kv_proj` in Wave 2 on `origin/sr-24/a4-joint-v5` & `origin/sr-35/kernel-a4-sconv-kv`), plus distributed-safe `select_kv_impl`.

---

## Clean Drop-In Merge Trees (`0` benchmark code, `10/10` `preflight.py` PASS)

- **Wave-1 Unified 3-Way Area A4 (`job 19` Smoke PASS + `job 20` 4-Shape x 200-Step + 4-Arm `ABBA` + Dev Score PASS, `dev_bpb = 0.79690`)**:
  - Directory: `sr-24/a4-joint-v2-merge/` on `origin/sr-24/a4-joint-v2` (code frozen on `job 19` + `job 20` verified sources).
  - **8xH100 `job 20` Full-Ladder 4-Shape x 200-Step + 4-Arm `ABBA` Readout (`a4_joint_v3a_all4_p200.tar.gz`, `sha256=bb71d7de...`, `ok=True`, `dev_bpb=0.79690`, `roundtrip=True`, `offsets=True`, `causal=True`, `stateless=True`, `dev_access=[]`)**:
    - **`130M`**: **`1.0855x` faster** (`202.63 -> 186.67 ms/step`, **`-15.95 ms/step`**; `max_rank_med: 202.58 -> 186.63 ms`), `mem 18.38 -> 16.91 GiB` (`-1.47 GiB`), `step1 |dL| = 0.000e+00`, `max |dL| = 0.02422 <= 0.14`, `tail10 |dL| = 0.01182`.
    - **`300M`**: **`1.0812x` faster** (`341.18 -> 315.56 ms/step`, **`-25.63 ms/step`**; `max_rank_med: 341.10 -> 315.50 ms`), `mem 36.73 -> 34.66 GiB` (`-2.07 GiB`), `step1 |dL| = 0.000e+00`, 4-arm `ABBA` `self_band base(max=0.2629, fin=0.0702) cand(max=0.3018, fin=0.0513)`, `min_cross(max=0.0745, fin=0.0058)`.
    - **`520M`**: **`1.0750x` faster** (`1850.68 -> 1721.54 ms/step`, **`-129.14 ms/step`**; `max_rank_med: 1850.65 -> 1721.50 ms`), `mem 49.39 -> 46.51 GiB` (`-2.88 GiB`), `step1 |dL| = 0.000e+00`, `max |dL| = 0.07313 <= 0.14`, 4-arm `ABBA` `self_band base(max=0.1645, fin=0.0031) cand(max=0.2020, fin=0.0065)`, `min_cross(max=0.0731, fin=0.0051)`.
    - **`1.2B`**: **`1.0434x` faster** (`3666.85 -> 3514.18 ms/step`, **`-152.66 ms/step`**; `max_rank_med: 3666.82 -> 3514.17 ms`), `mem 33.66 -> 33.51 GiB`, `step1 |dL| = 0.000e+00`, `final |dL| = 0.00721 <= 0.01`, `tail10 |dL| = 0.00456`, 4-arm `ABBA` `min_cross(max=0.1242, fin=0.0000)`.
    - **Part A `[scale3]` & `[res4_bwd]`**: `0` ULP forward & backward diffs across all 4 ladder widths (`C = 512, 768, 1024, 2048`).
    - **Part B `dynamic_sconv_kv_proj` (`packed=ON` across all 4 ladder shapes)**: `130M` `0.730 -> 0.529 ms` (`1.38x`), `300M` `1.112 -> 0.715 ms` (`1.56x`), `520M` `0.741 -> 0.497 ms` (`1.49x`), `1.2B` `1.451 -> 1.001 ms` (`1.45x`), `kern_nbad=0, y_diff=0`.
    - **Part C `static_sconv_kv`**: `130M` `47.7 / 66.5 us`, `300M` `75.6 / 114.0 us`, `520M` `48.6 / 64.0 us`, `1.2B` `74.9 / 111.5 us`.
- **Wave-2 Unified 3-Way Area A4 (`Part A u4_*` + `Part B packed=ON` + `Part C static_sconv_kv_proj`)**:
  - Directory: `sr-24/a4-joint-v5-merge/` on `origin/sr-24/a4-joint-v5`.
- **Standalone Part B Only**:
  - Directory: `sr-24/a4-dyn-sconv-kv-proj-merge/` on `origin/sr-24/a4-dyn-sconv-kv-proj`.

---

## Live `1.2B` Ladder (`gd_a2 + sac_full`, `#8ed854e #32`, `#aad67c1 #33/#35`, `#10011f2 #41`) Synergy & `-5.50 GiB` HBM Relief

Area A4 composes cleanly with the live `1.2B` **`gd_a2 + sac_full`** stack (`step 29,986 -> 35,983` at `2.75 s/step`, `68.84 GB` peak memory vs `72.0 GiB` cap per `#10011f2 #41`):
1. **Part A (`static_sconv_res` `res3/res4` & `static_sconv_scale` `scale3`, `store_y=False`) — `-4.38 GiB` HBM Relief on `sac_full` (`36` post-sublayers)**:
   - Stock `sac_full` (`save_sc=True`) saves `sc_out` (`[32768, 2048]` BF16 = `128 MiB/L`) across all `36` post-sublayers (`18` `_SacSconvScale*Fn` + `18` `_SacMlpTailFn` = **`4.38–4.50 GiB`**, accounting for `68.83 GiB` `sac_full` vs `64.46 GiB` `sac_mm` in `#aad67c1 #34/#35`).
   - Part A's `static_sconv_res(..., store_y=False, bwd2=3)` (`res3/res4`) and `static_sconv_scale(...)` (`scale3`) fuse `static_sconv + SublayerScale (+ residual_add)` into a single Triton pass AND compute `(dx, dw, dscale)` in backward without saving `sc_out` (`store_y=False`, `0` extra forward replay!).
   - In `sr43_sac_ckpt.py` (`_sac_attn_post_and_residual` lines 694–731 and `_sac_mlp_sac_mm_exec` lines 793–805), `sac_full` already dispatches `M.static_sconv_res` (non-boundary attn + all MLP tails) and `M.static_sconv_scale` (boundary attn) whenever `M.G2_EPILOGUE and M.G2_KERNEL` (`M.G2_BWD2 = 3`, `M.G2_BOUNDARY = True`).
   - **Minimal fixed-mode `inkling_ckpt.py` `sac_full` port (`#aad67c1 #33` item 5)**: `inkling_ckpt._pre` already dispatches `M._SLIDE_PRE` (Part C) and `M._FULL_PRE` (Part B) with `0` edits; in `sac_full`'s post helpers (`when M.G2_EPILOGUE and M.G2_KERNEL`), replacing the 3 `sac_sconv_*` calls with:
     - boundary post-attn: `residual = M.static_sconv_scale(proj, blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale)`
     - non-boundary post-attn: `residual = M.static_sconv_res(proj, blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale, block_residual, False, M.G2_BWD2)`
     - post-mlp tail: `new_h = M.static_sconv_res(mlp_out, blk.post_mlp_sconv, same1, same2, same3, blk.post_mlp_scale, residual, (dtype == torch.bfloat16), M.G2_BWD2)`
     gives the full `-4.38 GiB` Part A + `-1.125 GiB` Part B = **`-5.50 GiB` HBM savings** on `1.2B` `sac_full`.
2. **Part B (`dynamic_sconv_kv_proj`) — `-1.125 GiB` HBM Relief on `sac_full` (`3` full-attention `_FULL_PRE` layers `L3, L9, L15`)**:
   - Under `sac_full`, `sac_full_block` calls `inkling_ckpt._pre` uncheckpointed. Stock PyTorch `dynamic_sconv` (`torch.compile` AOTAutograd) saves **`6 x 64 MiB = 384 MiB/layer = 1.125 GiB`** of FP32 padded `dynamic_sconv` intermediates across `L3, L9, L15` (`#aad67c1 #35`).
   - Part B's `dynamic_sconv_kv_proj` custom op saves only `kv_all` (`[32768, 1056]` BF16 = `66 MiB/layer`, replacing `k_raw, v_raw, k_dyn, v_dyn` of identical size) and eliminates **100% of those `1.125 GiB` FP32 padded intermediates** (`0 B` extra saved memory).
3. **Part C (`static_sconv_kv` / Wave-2 `static_sconv_kv_proj`) — `+0 B` Extra Saved Memory & `6 -> 3` KV GEMMs (`15` sliding `_SLIDE_PRE` layers)**:
   - Dispatched automatically via `M._SLIDE_PRE` inside `sac_full` with `0` edits to `sr43_sac_ckpt.py`; Wave-2 `static_sconv_kv_proj` saves `kv_all [32768, 1024]` BF16 = exact same `64 MiB/L` as stock `k_raw + v_raw`.
4. **Combined `1.2B` `sac_full` Impact**: Drops `1.2B` `sac_full` peak memory by **`~5.50 GiB` (`68.84 GB -> ~63.3 GB`, `~8.7 GiB` below the `72.0 GiB` cap)** while accelerating every single short-conv site across all 18 layers (`36` post-sublayers + `15` sliding KV + `3` full dynamic KV)! Live boundary resume (`gd_a2 + sac_full -> gd_joint_opt + sac_full + Unified Area A4` and stripped Host `sac_full`) verified under `TRITON_INTERPRET=1` (`|dLoss_3| = 0.00e+00`, `max_|dGrad| = 2.98e-8`, `inf_diff = 0.0`).

---

## `#8ed854e #32` & `#aad67c1 #33` Host Code-Review Checklist (All Verified via `test_host_review_rules.py`)
1. **Older kernel sets untouched when files are taken whole**: `model.PRE_A4_KERNEL_SETS = ("v2_base", "gd_g1", "gd_g1h128", "gd_a2")` and `model.set_a4_enabled(enabled: bool)` inside `model.configure_kernel_set(...)` + `train.py` leave `v2_base`, `gd_g1`, `gd_g1h128`, and `gd_a2` 100% unchanged while enabling Area A4 on `"gd_joint_opt"` (or `"gd_a4"`). All 12 non-A4 files are byte-identical to `origin/sr-53/v2-g1-hd128-w8`.
2. **Zero import-time environment or Dynamo/Inductor mutation**: isolated `python3 -I` import of `inkling_static_sconv`, `inkling_sconv`, `sr35_static_sconv_kv`, and `model` mutates zero `os.environ` keys (`TRITON_CACHE_DIR`, `TMPDIR`, `TEMP`, `TMP`, etc.) and zero Dynamo/Inductor globals.
3. **Visible `ValueError` on unsupported shapes/variants**: all Part A, B, and C launchers raise `ValueError` explicitly on unsupported shapes or unknown variant names so pickers fall back visibly.
4. **Fixed deterministic modes**: no VRAM-dependent auto-mode branching that alters math; all selectors run inside rank-0 `try/except` + `dist.broadcast_object_list` before `M.compile_blocks()`.

### Additive Composition at Shared Wave-2 Sublayer Helpers (`A4 + A5 + A6 + A11`)
1. **`_sliding_attn_pre_kv` (`A4 Part C` -> `A5`)**: compute `k_conv_2d, v_conv_2d = static_sconv_kv(...)` (or `static_sconv_kv_proj(...)`), then pass `k_conv_2d.view(N, KV, hd), v_conv_2d.view(N, KV, hd)` into `sr38_qk_clip_norm.qk_rel_clip_scale(...)`.
2. **`_full_attn_pre` (`A4 Part B` -> `A5`)**: compute `k_conv, v_conv = dynamic_sconv_kv_proj(...)`, then pass `k_conv.view(N, KV, hd), v_conv.view(N, KV, hd)` into `sr38_qk_clip_norm.qk_rel_clip_scale(..., log_scale)`.
3. **`_mlp_normed_sconv_res_k` (`A6` -> `A4 Part A`)**: compute `out = _A6_MLP.mlp_core(h, wg, wu, wd, gate_cap, up_cap)`, then pass `out` into `static_sconv_res(out, pm_sconv_w, same1, same2, same3, pm_scale, residual, out_dtype == torch.bfloat16, bwd2)`.
4. **`sr63_cuda_graphs._full_block_post` (`A4 Part A` + `A11` CUDA graphs at `130M`/`300M`/`520M`)**: all three Area A4 kernel files have `0` steady-state `.item()` / `.cpu()` / `synchronize()` calls (100% CUDA-graph safe). In `sr63_cuda_graphs._full_block_post` (`not eff_ckpt`), also check `getattr(M_mod, "G2_KERNEL", False)` and dispatch `M_mod._ATTN_POST_SCALE_K` (boundary) / `M_mod._ATTN_POST_RES_K(..., M_mod.G2_BWD2)` (non-boundary) and `M_mod._MLP_POST_RES_K(..., M_mod.G2_BWD2)` (matching `Block.forward` in `model.py:1512-1565`).

### Per-Part Runtime Switches
- **Part A (`inkling_static_sconv`)**: `M.G2_EPILOGUE` (`bool`), `M.G2_KERNEL` (`bool`), `M.G2_BWD2` (`0..3`), `M.G2_BOUNDARY` (`bool`)
- **Part B (`inkling_sconv`)**: `inkling_sconv.set_mode(1)` (`0` = PyTorch ref, `1` = Triton), `inkling_sconv.USE_PAIRED_KV` (`bool`), `inkling_sconv.USE_PACKED_KV_PROJ` (`bool`)
- **Part C (`sr35_static_sconv_kv`)**: `M.set_kv_sconv_mode(True)`, `sr35_static_sconv_kv.USE_PACKED_KV_PROJ` (`bool` in Wave 2)

### Verification Commands
```bash
TMPDIR=/tmp PYTHONDONTWRITEBYTECODE=1 python3 /opt/start/tools/preflight.py \
  /tmp/forum/sr-24/a4-joint-v2-merge \
  --nanotb-root /tmp/nanotb_pf_root \
  --train-args "--seq_len 1024 --layers 2 --batch 2 --micro 1"

PYTHONDONTWRITEBYTECODE=1 python3 /tmp/forum/sr-24/test_host_review_rules.py
```
