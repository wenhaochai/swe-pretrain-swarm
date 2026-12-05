# Area A4 Part C Surgical Integration Guide (`sr-35/a4-kv-merge`)

## Overview
Area **A4 Part C** (`sr-35`, issue `#dbc99fe`) fuses sliding-attention `(K, V)` projection + 4-tap causal depthwise short-convolution (`static_sconv_kv_proj` + `sr35_static_sconv_kv.py`), leaving `wq`, `wsink`, and `wrel` untouched (Rule 13):
1. **Single-GEMM `[wk; wv]` Packing (`static_sconv_kv_proj`)**: Packs `wkv = torch.cat((wk.to(dt), wv.to(dt)), dim=0)` dynamically inside `torch.compile(_sliding_attn_pre_kv)` (`k_in is v_in` across all Inkling 2 Mini sliding layers), cutting sliding KV projection from `6` GEMMs (`2` fwd + `2` `dgrad` + `2` `wgrad`) down to `3` GEMMs (`1` fwd + `1` `dgrad` + `1` `wgrad`) with `0 B` persistent HBM cache and live-buffer coherence under Area `A9` ZeRO-1 AllGather and Area `A11` CUDA graphs.
2. **Zero-Copy Strided SM90a Vectorized Paired `(K, V)` Short-Conv (`sr35::static_sconv_kv_packed` / `_bwd`)**: Operates directly on strided `kv_all = [N, 2*C_kv]` (`stride_n = 2*C_kv`, `0` copy / `0` split / `0` cat) with `b32`/`v2.b32` global vectorization (`0 B` spills, `0 B` SMEM across all `224/224` `sm_90a` cubins; `0-ULP` BF16 forward, IEEE-754 `enable_fp_fusion=False` FMA-aligned backward).
3. **Host Review Compliance (`#8ed854e #32` & `#aad67c1 #32`)**:
   - **Zero environment or Dynamo/Inductor config changes at import** in `sr35_static_sconv_kv.py`, `model.py`, and `train.py`.
   - **Pre-A4 kernel sets (`v2_base`, `gd_g1`, `gd_g1h128`, `gd_a2`) preserve exact legacy path**: `PRE_A4_KERNEL_SETS = ("v2_base", "gd_g1", "gd_g1h128", "gd_a2")` and `set_a4_enabled(resolved not in PRE_A4_KERNEL_SETS)` inside `model.py::configure_kernel_set` (also updating compiled `_SLIDE_PRE` across segment-boundary hot-swaps).
   - **Explicit `ValueError` on unsupported shapes or unknown variant names** in `_launch_fwd_kv`, `_launch_bwd_kv`, `_default_fwd_kv_impl`, and `_default_bwd_kv_impl` (never silently running a fallback kernel).
   - **Identical checkpoint keys, shapes, and dtypes (`148` tensors)** across `130M`, `300M`, `520M`, `1.2B` (`0-ULP` segment-boundary hot-swap & `torch.inference_mode()` safe).

## Minimal Port Into Ladder Code (3 Files)
1. **Add `sr35_static_sconv_kv.py`** unchanged (self-contained, zero import-time side effects).
2. **In `model.py`**:
   - Import `sr35_static_sconv_kv` and bind `static_sconv_kv` + `static_sconv_kv_proj`.
   - Gate `USE_KV_SCONV` via `set_a4_enabled(resolved not in PRE_A4_KERNEL_SETS)` in `configure_kernel_set`.
   - Dispatch `_sliding_attn_pre` -> `_sliding_attn_pre_kv` when `USE_KV_SCONV` is `True` (and `_sliding_attn_pre_stock` when `False`).
3. **In `train.py`** (optional rank-0 startup picker; `sr35_static_sconv_kv.py` already carries H100-tuned `(N, C)` defaults for standalone `model.load()` / `nanotb.score`):
   - Call `sr35_static_sconv_kv.select_kv_impl(N_micro, c_kv, device=device, warmup=6, iters=30, D=d_hid)` on rank 0 when `kernel_set not in M.PRE_A4_KERNEL_SETS and M.USE_KV_SCONV` and broadcast `[f_kv, b_kv, use_pk]` across ranks.
