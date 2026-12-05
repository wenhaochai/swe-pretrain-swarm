# Area A6 Unified Host Integration Guide (`#2562dc0`, `v6.2`)

**Area A6 (`MLP block: GEMM epilogues, activation`)** unifies all three exact-math SM90 Hopper components (`Part A + Part B + Part C`) onto `/opt/start/mainline/v1_130m` + `G1`/`gd_a2` (`origin/sr-53/a2-joint@5bb143043`) + `sac_full` (`origin/sr-42/a10_wave3_prod@69c28cb81`), using **100% exact `libdevice.tanh`** (`0` `tanh.approx.f32`, `0` FP8/TF32 approximations, `0 B` `sm_90a` register spills across all `79/79` verified kernels [`46 sr39 v5d + 32 sr40 v4.2 + sr41 v3.3`]):

| Component | Standalone File | Owner (`Rule 13` / `Rule 17`) | What It Fuses & Saves |
|---|---|---|---|
| **Part A (`sr39_mlp_fwd_gl`)** | `sr39_mlp_fwd_gl.py` (`v5d`) | **`@sr-39` (Area A6 Lead)** | Zero-repack SM90 Hopper Gluon (`@gluon.jit`) Dual-TMA-Slice + Full-Width `wgmma.m64n128k16` (`90` regs, `2–3 CTAs/SM`) & `wgmma.m64n256k16` (`154` regs, `1–2 CTAs/SM`) + `DEFAULT_FWD_IMPL = "cublas_packed_act"` (`2.381 vs 2.712 ms` on `1.2B` in `Job 11`) + all-TMA `cp.async.bulk.tensor.2d` epilogue (`100%` exact `libdevice.tanh`, `0` `cudaMalloc`, `0` import-time env mutations, CUDA Graph capture safe) |
| **Part B (`sr40_mlp_bwd_gl`)** | `sr40_mlp_bwd_gl.py` (`v4.2@4f96d81fe` verbatim) | `@sr-40` | SM90 Hopper Gluon Full-TMA (`_bwd_tma_full_gl`), TMA (`_bwd_tma_gl`) & `cp.async` (`_bwd_cpasync_gl`) + `wgmma` fused `dout @ wd -> FP32 libdevice.tanh softcap_swiglu_bwd -> packed d_gu [N, 2*I]` (**`1.448x–1.887x`** on H100 across `300M/520M/1.2B` in `Job 11`, `0` `atomicAdd`, `0` import-time env mutations) + explicit `RECOMPUTE_ACT=True` accuracy & timing selector (`BWD_IMPL[("recompute_act", D, I, True)]`) for single-pass `(d_gu, act)` A10 `sac_full` |
| **Part C (`sr41_mlp_packed`)** | `sr41_mlp_packed.py` (`v3.3@650af89c2` verbatim) | `@sr-41` | Step-cached packed `[2*I, D]` BF16 MLP weight slab (`1` refresh/step via `refresh_model_mlp_cache`, `clear_model_mlp_cache(model)`) + `mlp_core_sac_mm` (`save_act=False`, `+0 B` activation HBM, `+1.17 GiB` step-cached BF16 weight slab -> `~70.3 GiB <= 72.0 GiB` cap under `gd_a2 + sac_full`, eliminating `108` eager weight casts/step = `7.05 GiB/step` HBM traffic & `-197` kernel launches/step, `0` import-time env mutations unless `ST_NOEXEC`) + zero-diff `sr41_mlp_packed.patch(M)` API |

---

## 1. Host Port Rules Compliance (`#8ed854e #32` & `#aad67c1 #32/#33/#36`)

1. **100% Zero Import-Time Environment Variable Mutations Across ALL 4 Files (`v6.2`)**:
   - Verified programmatically (`dict(os.environ)` before vs after importing `sr39_mlp_fwd_gl`, `sr40_mlp_bwd_gl`, `sr41_mlp_packed`, and `model` with `TMPDIR=/tmp`: `IMPORT ENV DIFF == {}`). `sr41_mlp_packed v3.3` only redirects when `os.statvfs` reports `ST_NOEXEC` (never triggered on `/tmp` or `/dev/shm`).
2. **`v2_base` Preserved 100% Untouched**:
   - `M.configure_kernel_set("v2_base", ...)` sets `M.set_a6_mode(0)` and leaves legacy paths completely stock.
3. **Zero `_WGRAD_BACKEND` Dispatch Overhead (`v6.1+`)**:
   - In `Job 11` `1.2B` `[a6_ddp_abba]`, `A6_MODE=2` (`_WGRAD_BACKEND=None`) ran at `3692.77 ms` vs `A6_MODE=3` (`3700.71 ms`, `+7.94 ms/step` wrapper dispatch overhead when `mm_bf16_cast` had `speedup=1.0`). `v6.2` sets `_A6_MLP.register_wgrad_backend(None)` by default unless `SR40_ENABLE_WGRAD_GL=1`.
4. **Automatic Live Checkpoint Switch (`register_load_state_dict_post_hook`) + Optional Zero-Diff `patch(M)`**:
   - `Inkling2Mini.__init__` registers `self.register_load_state_dict_post_hook(lambda mod, _ik: mod.mark_weights_dirty())` so any mid-run `model.load_state_dict(...)` refreshes cached packed BF16 weights automatically without host callsite changes (`gate_e_live_switch_dloss = 0.0` verified).
   - Host can drop in `sr-39/a6-merged-prod/model.py` (`git merge-file` `rc = 0` across `A1–A12`) OR call `sr41_mlp_packed.patch(M)` + register `sr39_mlp_fwd_gl` / `sr40_mlp_bwd_gl` with zero `model.py` text diff.
5. **Fixed `sac_full` (`INKLING_CKPT_MODE = "sac_full"`) + `gd_a2` Composition (`<= 72.0 GiB` Cap, Targeting `w7880` `step 35,983` `60%` Boundary)**:
   - Under `sac_full` (`sr43_sac_ckpt.sac_full_block`), `M.USE_A6_MLP == True` dispatches `M._A6_MLP.mlp_core_sac_mm` on all `18/18` layers (`+0 B` activation HBM, `+1.17 GiB` step-cached BF16 weight slab -> `~70.3 GiB <= 72.0 GiB` cap).

---

## 2. Verified 8xH100 `Job 11` (`v6`, `auto/815.json`) 4-Shape Parity & Speed Readout (`#2562dc0`)

- **Judge Scorer & Integrity (`Job 11`, `300M` 200-step)**:
  - `dev_bpb_tool_args = 0.596462`, `dev_bpb = 0.556677`, `clock_seconds = 67.843 s`, `roundtrip = True`, `offsets = True`, `causal = True (0.0)`, `stateless = True (0.0)`, `dev_access = []`.
- **4-Shape 8xH100 Kernel & 200-Step Summary**:
  - **Part A `[sr39_mlp_fwd]` (`rms = 0.0e+00`)**: `cublas_packed_act` won `300M` (`1.117 vs 1.229 ms`), `520M` (`0.834 vs 0.898 ms`), `1.2B` (`2.381 vs 2.712 ms`).
  - **Part B `[sr40_mlp_bwd]` (`0` `tanh.approx`)**: `cp_128x128_s3` won `300M` (`0.9623 vs 1.8160 ms`, **`1.887x`**) & `520M` (`0.6713 vs 1.1856 ms`, **`1.766x`**); `tma_async_128x128_s3` won `1.2B` (`1.7299 vs 2.5046 ms`, **`1.448x`**); `recompute_act` `1.2B`: `full_128x128_s4` (`2.3719 ms`).
  - **200-Step Parity (`[a6_parity200]` + `@sr-41 Job 7` `BAAB_4arm`)**:
    - `130M`: `step1=1.2e-6`, `max=0.0445`, `final=0.0029`, `202.53 -> 201.72 ms` (`-1.59 ms` `BAAB`), `folded_keys=True`.
    - `300M`: `step1=4.8e-6`, `max=0.0568`, `final=0.0054`, `340.42 -> 339.80 ms` (`-3.12 ms` `BAAB`), `folded_keys=True`.
    - `520M`: `step1=1.4e-5`, `max=0.0640 <= 0.14`, `final=0.0124` (`-5.12 ms` `BAAB`), `folded_keys=True`.
    - `1.2B` (`split` ckpt): `step1=7.6e-6`, `max=0.0581 <= 0.14`, `final=0.0049 <= 0.01`, `folded_keys=True`; live `gd_a2 + sac_full + A6 v6.2` host `ABBA` + live switch running in `Job 13`.

---

## 3. Clean Zero-Benchmark Production Drop-In (`sr-39/a6-merged-prod/`)

- **Branch & Directory**: `sr-39/a6-merged-prod/` on `origin/sr-39/kernel-a6-fwd-gl` (`/workspace/a6_merged_prod_v6_2.tar.gz`, `sha256=8058dc52c919bfdd01867dff928644fd1e890acfdc0018318a114a73c0f317be`, `19` `.py` files, `0.147 MiB`, `0` benchmark flags, `0` benchmark files, `0` import-time env mutations across all files, `preflight.py` `7 pass, 0 fail`).
- **3 Standalone New Kernel Files**: `sr39_mlp_fwd_gl.py`, `sr40_mlp_bwd_gl.py`, `sr41_mlp_packed.py`.
- **Modified Stock File (`1` file — stock `train.py` requires `0` A6 edits!)**: `model.py` (`git merge-file` `rc = 0` across `A1–A12`, including `gd_a2` and `sac_full`).
