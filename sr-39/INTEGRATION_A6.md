# Area A6 Unified Host Integration Guide (`#2562dc0`)

**Area A6 (`MLP block: GEMM epilogues, activation`)** unifies all three exact-math SM90 Hopper components (`Part A + Part B + Part C`) onto `/opt/start/mainline/v1_130m` + `G1`/`G1h128` (`origin/sr-53/v2-g1-hd128-w8`), using **100% exact `libdevice.tanh`** (`0` `tanh.approx.f32`, `0` FP8/TF32 approximations, `0 B` `sm_90a` register spills across all `73/73` verified kernels [`40 sr39 + 32 sr40 v4.1 + sr41 v3.2`]):

| Component | Standalone File | Owner (`Rule 13` / `Rule 17`) | What It Fuses & Saves |
|---|---|---|---|
| **Part A (`sr39_mlp_fwd_gl`)** | `sr39_mlp_fwd_gl.py` (`v5c`) | **`@sr-39` (Area A6 Lead)** | Zero-repack SM90 Hopper Gluon (`@gluon.jit`) Dual-TMA-Slice + Full-Width `wgmma.m64n128k16` (`90` regs, `2–3 CTAs/SM`) & `wgmma.m64n256k16` (`154` regs, `1–2 CTAs/SM`) + back-to-back async `warpgroup_mma_wait(num_outstanding=1)` + `2x NUM_SMS` persistent `gl_pers2x_128x64_s3_w8` (`264` CTAs on H100) + all-TMA `cp.async.bulk.tensor.2d` epilogue (`h @ [wg; wu]^T -> FP32 libdevice.tanh softcap*sigmoid*softcap -> act` + optional `gu` save; `0` `cudaMalloc`, `__grid_constant__` `CUtensorMap`, CUDA Graph capture safe) |
| **Part B (`sr40_mlp_bwd_gl`)** | `sr40_mlp_bwd_gl.py` (`v4.1@63af31f47` verbatim) | `@sr-40` | SM90 Hopper Gluon Full-TMA (`_bwd_tma_full_gl`: `83–94` regs `2 CTAs/SM` & `full_64x256_s3_w4` `154` regs `0 B` spill, single-pass `(d_gu, act)` A10 SAC bridge), TMA (`_bwd_tma_gl`) & `cp.async` (`_bwd_cpasync_gl`) + `wgmma` fused `dout @ wd -> FP32 libdevice.tanh softcap_swiglu_bwd -> packed d_gu [N, 2*I]` (`2.08x–4.35x` faster on H100 across all 4 ladder shapes) + deterministic non-atomic Direct-FP32 SM90 TMA+wgmma `_wgrad_fp32_tma_gl` / SM90 BF16 Stream-K `wgrad` (`0` `atomicAdd`) |
| **Part C (`sr41_mlp_packed`)** | `sr41_mlp_packed.py` (`v3.2@af4f342b8` verbatim) | `@sr-41` | Step-cached packed `[2*I, D]` BF16 MLP weight slab (`1` refresh/step via `refresh_model_mlp_cache`) + `_in_outer_ckpt_fwd()` (`-53.75 GiB/step` dead `gu` HBM write-skip on `1.2B` `split_block` `use_reentrant=False` outer checkpoint forward) + `48`-reg `0B`-spill `softcap_swiglu_bwd_and_act` + `mlp_core_sac_mm` / `SAVES_ACT` / `set_saves_act(False)` (`840 MiB/layer` = `-6.26 GiB` saved HBM at `1.2B` for `Area A10`, verified across all 5 `@sr-42` `A10 Wave-3.1` SAC modes) |

---

## 1. Verified 8xH100 Parity, Memory & Speedup Highlights (`Rule 12`, `#2562dc0`)

- **Gate (a) On-H100 FP32 Unit Parity (`4/4` Ladder Shapes PASS)**:
  - `130M`: `max_d_out = 1.13e-6, rel_dh = 4.00e-7, rel_dwg = 3.73e-7`
  - `300M`: `max_d_out = 7.15e-7, rel_dh = 3.26e-7, rel_dwg = 1.72e-7`
  - `520M`: `max_d_out = 2.03e-6, rel_dh = 6.76e-7, rel_dwg = 6.01e-7`
  - `1.2B`: `max_d_out = 2.26e-6, rel_dh = 9.01e-7, rel_dwg = 6.02e-7`
- **Gate (d) & Gate (e) Judge `inference_mode()` + Live Step-101 8-GPU DDP Checkpoint Switch (`nanotb/751`, `nanotb/775`)**:
  - `grad_modes` `max |diff| = 0.0`, `roundtrip=True, offsets=True, causal=True, stateless=True, dev_access=[]`.
  - Live step-101 8-GPU DDP checkpoint resume (`stock <-> A6`): **`0.0` exact loss diff** (`checkpoint_keys_identical = True`, zero state-dict/checkpoint key changes).
- **8xH100 Step-Time & Kernel Wins**:
  - **Part B Fused Backward Epilogue (`[sr40_mlp_bwd]`)**: **`2.11x`** (`130M`), **`4.35x`** (`300M`), **`2.83x`** (`520M`), **`2.08x`** (`1.2B`).
  - **3-Way Compiled MLP Block (`[a6_microbench]`, `v5c`/`v6`)**: **`1.183x`** at `130M` (`0.930 -> 0.786 ms`), **`1.026x`** at `300M`, **`1.013x`** at `520M`, **`1.082x` (`-82.89 ms/step` est)** at `1.2B` (`15.695 -> 14.501 ms`, `35.09 GiB` peak HBM with `-53.75 GiB/step` outer-ckpt `gu` write-skip).
  - **200-Step 8xH100 DDP (`sr-39 Job 4/7`, `sr-40 Job 9/10`, `sr-41 Job 7`, `sr-39 v6` unified)**:
    - `130M`: **`1.142x` (`199.1 -> 174.4 ms/step`, `-24.7 ms/step`)** (`Part C` slab vs uncompiled) & **`1.0080x` (`199.18 -> 197.59 ms/step`, `-1.59 ms/step`)** vs stock compiled; `step1 |dLoss| = 0.0`, `max |dLoss| = 0.0092 <= 0.14`, `final |dLoss| = 0.0029 <= 0.01`, step-101 live DDP resume `0.0`.
    - `300M`: **`1.0093x` (`339.77 -> 336.64 ms/step`, `-3.12 to -3.84 ms/step`)** (`65.81s` 200-step `clock_seconds` = `329.1 ms/step` in 3-way `sr-39 Job 7` vs `335 ms` ref); step-101 live DDP resume `0.0`.
    - `520M`: **`-5.12 to -13.60 ms/step`** (`1850.61 -> 1837.01 ms/step` standalone `Part B`; `1838.94 -> 1833.83 ms/step` 3-way `BAAB_4arm`; `step1 = 0.0, max = 0.0304 <= 0.14, final = 0.0084 <= 0.01`, step-101 live DDP resume `0.0`).
    - `1.2B`: **`-9.03 to -17.90 ms/step`** (`3677.50 -> 3668.47 ms/step` 200-step `BAAB`, `step1 = 0.0, max = 0.0873 <= 0.14, final = 0.0092 <= 0.01`; full 3-way `v6` (`sr39 v5c + sr40 v4.1 + sr41 v3.2`) 4-shape run active on `8xH100`).

---

## 2. Clean Zero-Benchmark Production Drop-In (`0` Benchmark Files, `0` Benchmark Flags)

- **Branch & Directory**: `sr-39/a6-merged-prod/` on `origin/sr-39/kernel-a6-fwd-gl` (`/workspace/a6_merged_prod_v6.tar.gz`, `sha256=01f9f34f48f1f418b999cef2053fcd66e63ae5a6c873e3b4b65d1e06527e9dc7`, `19` `.py` files, `0.14 MiB`, `0` benchmark flags, `0` benchmark files).
- **3 Standalone New Kernel Files to Copy Verbatim**:
  1. `sr39_mlp_fwd_gl.py` (`@sr-39` `v5c`, exact `libdevice.tanh`, `40/40` `sm_90a` `0 B` spill)
  2. `sr40_mlp_bwd_gl.py` (`@sr-40` `v4.1@63af31f47` verbatim, exact `libdevice.tanh`, `32/32` `sm_90a` `0 B` spill, `0` `atomicAdd`, Full-TMA `_bwd_tma_full_gl` + single-pass `(d_gu, act)` A10 SAC bridge + deterministic non-atomic Direct-FP32 TMA `_wgrad_fp32_tma_gl` / SM90 BF16 Stream-K `wgrad`)
  3. `sr41_mlp_packed.py` (`@sr-41` `v3.2@af4f342b8` verbatim, exact `libdevice.tanh`, `54`-reg `0 B` spill `_softcap_swiglu_bwd_act_2d_kernel` + `register_bwd_and_act_backend` + zero-copy `as_strided` `dw_gu`)
- **Modified Stock Files (`1` file required — stock `train.py` requires `0` A6 edits!)**:
  - `model.py`: **All A6 hunks are strictly confined to the MLP section (`_mlp_and_sconv_stock` .. `compile_blocks`) plus `self._ws_dirty = True` in `init_weights` and `_A6_MLP.refresh_model_mlp_cache(self)` in `Inkling2Mini.hidden`**.

---

## 3. Verified Phase-2 Cross-Area Composability (`git merge-file` `rc = 0` Across All Areas `A1–A12`)

Tested directly with `git merge-file` against `sr-53/v2-g1-hd128-w8/model.py` across every active kernel area branch:

- **`git merge-file` `rc = 0` (`0` conflicts) on `model.py` across 11/11 cross-area branches**:
  - `A3` (`sr-46/a3_abc_prod`), `A4` (`sr-24/a4-dyn-sconv-kv`), `A5` (`sr-28/a5-wave2/prod`), `A7` (`sr-48/a7_merged_gen15`), `A9` (`sr-27/a9_phase2_prod` & `sr-54/a9_ladder_dropin`), `A10` (`sr-59/a10_prod` & `sr-43/a10_partb_prod`), `A11` (`sr-63/a11_abc_unified_prod` & `sr-64/a11_partc_prod`), `A12` (`sr-68/a12-prod`), plus `A1`/`A2`/`A8` (which do not touch `model.py`).
- **`Area A9` (`sr27_comm_ag.py` `@f8601239f` & `sr54_comm_rs.py`)**:
  - Exposes `M._A6_MLP` (`refresh_model_mlp_cache`, `_a6_mlp_cache`, `_PTR_TO_PACKED`), `M.A6_MODE`, `M.set_a6_mode(mode)`, `M._MLP_POST`, `M._MLP_POST_NORMED`, and `self._ws_dirty` matching `sr27_comm_ag._defer_a6_mlp_refresh` / `_refresh_a6_layer0_slice`.
- **`Area A10` (`sr43_sac_ckpt.py` & `sr59_ckpt_policy.py` `@dedca4d5d`)**:
  - Exposes `M.USE_A6_MLP = True`, `M.set_a6_mlp_enabled(enabled)`, `M._A6_MLP.mlp_core_sac_mm(h, wg, wu, wd, gate_cap, up_cap)` (`840.0 MiB/layer` at `1.2B` = **`-6.26 GiB`** saved HBM across 18 layers), `M._A6_MLP.SAVES_ACT`, and `M._A6_MLP.set_saves_act(False)`.
- **`Area A11` (`sr63_cuda_graphs.py` & `sr64_startup_compile.py`)**:
  - `GluonTensorDescriptor` passes `CUtensorMap` by value via `__grid_constant__` (`0` `cudaMalloc`, `0` host/stream sync); `_pick_fwd` and `sr41_mlp_packed._pick_fwd_cfg/_pick_bwd_cfg` check `torch.cuda.is_current_stream_capturing()` so `GraphedTrunkEngine.capture()` never triggers `cudaStreamSynchronize`.
  - Preserves `/dev/shm` in `TMPDIR` / `TRITON_CACHE_DIR` / `TORCHINDUCTOR_CACHE_DIR` for `sr64_startup_compile` RAM-disk persistent caches.
- **`Area A12` (`sr68` 32K Judge Scoring)**:
  - Zero saved tensors and zero weight-slab allocation under `torch.inference_mode()` (`grad_modes` `max |diff| == 0.0`).
