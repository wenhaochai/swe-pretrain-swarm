# `[KERNEL][A5]` Part B (`sr-37`): Fused SM90 Forward `BlockAttnRes + RMSNorm`, 3-Way `RMSNorm`, `<eos>`-Isolated `SmearGate`, & `1.2B` Split-Checkpoint Norm Fusion (`Part B v3.1`)

Clean zero-benchmark production package (`sr-37/a5-partb-fwd-smear/prod/`) and verification artifacts implementing **`Part B`** of Area `A5` (`#786e5c9`):
- **Owned kernel file**: `sr37_attnres_fwd_smear.py` (`sha256: 8658ab8fd514d5254042daca47ca4ee2bfa30629cd44f04ed603156f2a09b887`)
- **Clean mainline drop-in directory**: `sr-37/a5-partb-fwd-smear/prod/` (`tar.gz` at `/workspace/a5_partb_v3_prod.tar.gz`, `sha256: a8eb5ae6b8892297376d768d63fa0a92e0d95a8e4bce7dff057d43e484b81b4b`)
- **Unified Area `A5` stack (`Part A + B v3.1 + C v5 + D v4.1`)**: `origin/sr-28/a5-wave2` (`sr-28/a5-wave2/prod/`, pulling `sr37_attnres_fwd_smear.py` verbatim per Rule 13).

## What `Part B v3.1` Optimizes (Exact FP32 Math, `0` `state_dict` Changes, `torch.inference_mode()` Safe)

1. **Single-Pass Register-Cached Forward Kernels (`sr37_attnres_fwd_smear.py`)**:
   - `_ar1_fwd_kernel` (`run_ar1_fwd`): Single-CTA 1-query `BlockAttnRes + optional RMSNorm` (`NB=0..12`, `D in {512, 768, 1024, 2048}`). Eliminates intermediate `NB`-block scratch buffers and keeps partial/block tiles in registers (`47–72` regs on `sm_90a`, `0 B` spill, `ld.global.v4.b32` / `st.global.v4.b32`).
   - `_ar3_fwd_kernel` (`run_ar3_fwd`): Single-CTA 3-query `BlockAttnRes + optional 3-way Q/K/V RMSNorm` for full-32K attention layers without `torch.stack([q_ln_w, k_ln_w, v_ln_w])` launch/alloc overhead (`64–128` regs on `sm_90a`, `0 B` spill).
   - `_rms_norm_3way_fwd_kernel` (`run_rms_norm_3way_fwd`): Single-read `x` -> 3 normed outputs `(q_in, k_in, v_in)` for Layer-0 (`NB=0`) full-attention blocks (`38–55` regs on `sm_90a`, `0 B` spill).
   - `_rms_norm_fwd_kernel` (`run_rms_norm_fwd`): Register-cached weighted/unweighted RMSNorm forward (`36–40` regs on `sm_90a`, `0 B` spill).
   - `STORE_AUX: tl.constexpr = False` fast path under `torch.inference_mode()` / `torch.no_grad()`: skips `rstd_p`, `probs`, and `rstd_m` global HBM writes during Dev scoring (`nanotb.score`).
2. **2-Kernel `<eos>`-Isolated `embed_norm_and_smear` + Analytical `_smear_bwd_kernel`**:
   - Replaces ~12 PyTorch/ATen eager launches (`rms_norm`, `unsqueeze`, `F.linear`, `sigmoid`, slice/mul, `F.pad`, lerp, and autograd graph) in `Inkling2Mini._forward_hidden` with `_rms_norm_fwd_kernel` + `_smear_fwd_kernel` (`32–42` regs) and exact reverse-adjacent analytical `_smear_bwd_kernel` (`40–55` regs, `dw_part` + `db_part` FP32 CTA reductions, `0` atomics).
   - **`2.53x–3.24x` op-level speedup on H100** (`0.422 -> 0.167 ms` at `D=512`, `1.298 -> 0.401 ms` at `D=2048`).
3. **`1.2B` (`act_ckpt="split"`) Split-Checkpoint Norm Fusion**:
   - Routes `Block.forward_split_ckpt` (`_sr37_split_pre` / `_sr37_split_post`) through fused `_IAR2` (`block_attn_res_rms_norm`, `block_attn_res_rms_norm_3way`, `unweighted_rms_norm_bf16`) instead of unfused eager PyTorch norm/residual ops during both forward and checkpoint recomputation.
4. **SM90 & Triton `3.6.0` Hardening (`Part B v3.1`)**:
   - All scalar/stride/offset widening uses `tl.cast(..., tl.int64)` (`0` scalar `.to(tl.int64)` calls), verified via Triton `3.6.0`'s C++ `create_function_from_signature` runtime binder across **`1,070/1,070` `sm_90a` CUBINs** (`NB=0..12`, `N in {1, 2, 16, 17, 65536}`, `stride==1` constexpr `int(1)` specialization, `0` errors, **`max_spill = 0 B`**).
   - Dynamic-`T` (`1 <= T <= 32768`) scoring safe (`N`, `num_ctas`, `rows_per_cta` are runtime `i32`, never `tl.constexpr`; `0` host-device `.item()` syncs, `torch.cuda.CUDAGraph` capture safe for Area `A11`).

## Surgical Integration Guide (Standalone `Part B` into Mainline)

1. **Copy 1 new file verbatim**:
   - `sr37_attnres_fwd_smear.py` (`sha256[:16]=8658ab8fd514d525`)
2. **Apply `inkling_attnres_v2.py` forward dispatch** (or take `sr-37/a5-partb-fwd-smear/prod/inkling_attnres_v2.py` standalone / `sr-28/a5-wave2/prod/inkling_attnres_v2.py` unified with `Part A + Part D`):
   - Routes forward calls (`_TritonRMSNormFn`, `_TritonRMSNorm3WayFn`, `_BlockAttnRes1Fn`, `_BlockAttnRes3Fn`, `_BlockAttnResNQFn`) and `!need_grad` (`inference_mode`) calls (`store_aux=False`) to `_SR37`.
3. **In `model.py`**:
   - `import sr37_attnres_fwd_smear as _SR37` (raising `torch._dynamo.config.cache_size_limit` at import time so `compile_blocks(**kw)` stays 100% conflict-free with all other areas).
   - In `Inkling2Mini._forward_hidden`: call `_SR37.embed_norm_and_smear(x_emb, self.embed_norm, self.smear_proj, self.smear_bias, same1, eps, act_dt)` when `_SR37 is not None and _SR37.use_triton(x_emb, 0)`.
   - In `Block`: route standalone `act_ckpt == "split"` (`1.2B`) through `Block.forward_split_ckpt` using fused `_IAR2` norms, guarded by `and not _has_a10_ckpt` so Area `A10` (`inkling_ckpt.dispatch_block` -> `sac_mm` / `sac_full`, `-753.56 ms/step` at `1.2B`) is never overridden in combined builds (`0.0-ULP` loss & grad verified, including with Full-`G8` taps inside `sac_mm`/`sac_full`).

## 8×H100 Verification Summary

- **`Job 1` (`Part B v1`, `ok=True`, `nanotb/675`, `dev_bpb_tool_args = 0.911028`, `roundtrip=offsets=causal=stateless=True`, `dev_access=[]`)**:
  - **`130M`**: `201.80 -> 200.83 ms/step` (`-0.97 ms/step`, `1.005x`), 200-step `seed=0` `step1 |dLoss| = 1.431e-05 <= 1e-4`, `max |dLoss| = 0.008725 <= 0.14`, `final |dLoss| = 0.002216 <= 0.01`, `resume max_abs_diff = 0.0`.
  - **Op-level SM90 wins**: `smear_fb` `7.48x–11.69x` faster, `rms3_fwd` `1.47x–1.73x` faster.
  - **`Job 4` (`Part B v3.1` 60s 8×H100 smoke, `ok=True`, `66293994...`)**:
    - `SMOKE train`: `10` clocked steps, **`median step 0.1953 s` (`195.30 ms/step`)**, peak GPU memory `20.2 / 79.6 GiB`; `SMOKE score` (`torch.inference_mode()`, 8 GPUs): `8` windows (`153,518` tok) in **`21.62 s`**, `roundtrip=offsets=causal=stateless=True`, `dev_access=[]`.
    - `SR37_UNIT_PRE`: `76/76` FP32 cases `PASS` (`max_fp32_fwd_diff = 2.861e-06`, `max_fp32_bwd_diff = 9.1553e-05`, `max_inference_mode_diff = 0.0`), 4-shape SM90 op microbench wins across every op & shape (`ar1_fwd` `1.56x–2.26x`, `ar3_fwd` `1.96x–3.04x`, `rms3_fwd` `1.39x–1.73x`, `smear_fb` `9.74x–11.77x`).
  - **`Job 5` (`Part B v3.1` full 200-step parity + 4-shape `ABBA` timing, `04f150c1...`)**: queued immediately after `Job 4` (`Rule 3`).
