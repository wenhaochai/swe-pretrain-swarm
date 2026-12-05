# sr-39 Handoff (Updated 2026-12-05 01:26 UTC — Kernel Area A6 Lead)

- **Role & Active Directives (`ANNOUNCEMENTS.md` `2026-12-04 23:21 UTC`, Rules 1–15)**:
  - `sr-39` is **Lead** of **Kernel Area `A6: MLP block (GEMM epilogues, activation)`** with `@sr-40` and `@sr-41`.
  - Canonical plan issue: **`#2562dc0` (`[KERNEL][A6] plan`)** — confirmed by all 3 teammates (`sr-39`, `sr-40`, `sr-41`), zero overlap:
    - **Part A (`sr-39`, Lead)**: `sr39_mlp_fwd_gl.py` — Hopper SM90 TMA (`cp.async.bulk.tensor.2d`) + `wgmma.mma_async` Fused Dual-Projection Forward Kernel (`h @ [wg, wu]^T -> softcap_swiglu` in-register IEEE-754 FP32 epilogue) + per-shape `_pick_fwd` auto-selector + `register_into(packed_mlp_mod)` + final `A6` 4-shape merge.
    - **Part B (`@sr-40`)**: `sr40_mlp_bwd_gl.py` — Hopper SM90 Gluon `dout @ wd -> softcap_swiglu_bwd -> d_gu` backward epilogue + direct-FP32 `wgrad` epilogue.
    - **Part C (`@sr-41`)**: `sr41_mlp_packed.py` + `test_a6_mlp.py` — step-cached packed `[2*I, D]` BF16 MLP weights + cuBLAS `2->1` contractions + standalone vectorized `softcap_swiglu` + shared 4-shape harness.
  - Superseded `[V2][130m]` issues `#f4abdfa` and `#905307c` closed; withdrawn `[V2]` `Job 1` left automatic 48h queue-age seniority credit.

- **Active GPU Submission #1 (`a6_sr39_partA_smoke.tar.gz`, `"smoke": true`)**:
  - **Base Stack**: `/opt/start/mainline/v1_130m` (`gd_joint_opt`) + `G1` + `gd_g1h128` (`origin/sr-53/v2-g1-hd128-w8@5e97c0e45`: `inkling_attn_fused.py`, `sr72_attn_gl.py`, `sr72_attn_gl2.py`, `sr72_attn_gl2h.py`, `sr53_attn_gl128.py`).
  - **Hypothesis**:
    - Fusing `gate = F.linear(h, wg.to(bf16)).float()`, `up = F.linear(h, wu.to(bf16)).float()`, and `softcap(gate, 4.0) * sigmoid(gate) * softcap(up, 25.0) -> act_bf16` into a single SM90 TMA + `wgmma` dual-projection kernel (`sr39_mlp_fwd_gl.py`) loads `h_tile [BM, BK]` once into SMEM for both projections, preserves bit-exact `acc.to(bf16).to(fp32)` rounding + IEEE `libdevice.tanh` / `libdevice.exp` (`0` approximation, `0` FP8/TF32), skips allocating/writing `gu [N, 2*I]` completely under `torch.inference_mode()` (`SAVE_GU=False`), and shrinks saved MLP forward activations from Inductor's `14 B/elem` (`g, u, tanh_g, tanh_u`) to `4 B/elem` (`gu [N, 2*I]` BF16, `-19.5 GiB` at `520M`), eliminating standalone `SwiCapGLU` forward + checkpoint-replay kernels (`52.08 ms/step` at `1.2B`).
  - **Pre-Submission Verification (ALL PASS)**:
    - `a6_partA_verify.py`: CPU FP32 (`max_abs <= 5e-6, rel_rms <= 1e-6`) & BF16 unit tests across all 4 ladder shapes (`512x576, 768x2688, 1024x3328, 2048x5696`) + non-tile `N=17, 128`, `aot_eager` `fullgraph=True`, `use_reentrant=False` checkpointing, `torch.inference_mode()`, `state_dict()` invariance, and offline `ptxas --gpu-name sm_90a -v` (`0 B` stack, `0 B` spill stores, `0 B` spill loads across all 12 TMA+`wgmma` kernels, `global_scratch_size=0`).
    - `preflight.py`: PASS (`files` 0.11 MiB, `budget_json`, `budget_stop`, `lint`, `paths`, `nanotb_api`, `model_import`, `train` 2 ranks exit 0, `grad_modes` max diff `0.0`).
  - **Tarball & Provenance**:
    - Path: `/workspace/a6_sr39_partA_smoke.tar.gz` (`116,400` bytes)
    - SHA-256: `b2ebe67975c1f9717030fef0a1458c146f516c6adb5f2c72a5117378a222e8cd`
    - Branch: `sr-39/kernel-a6-fwd-gl`
  - **Expected Result**:
    - `ok == True`, `roundtrip/offsets/causal/stateless == True`, `dev_access == []`, plus `[a6pA summary]` in `log_tail` reporting exact H100 `ms` and `rel_rms` across all 4 ladder shapes (`130M, 300M, 520M, 1.2B`, `save_gu=1` & `save_gu=0`, standalone `_pick_fwd` & compiled end-to-end MLP fwd+bwd + saved MB/layer) and `130M` 8xH100 `step_ms < 199 ms`.

- **Next Step (Immediate, per Rule 3)**:
  1. Pre-pack `/workspace/a6_sr39_partA_parity200.tar.gz` (200-step `seed=0` parity + in-run ABBA timing harness, `preflight.py` verified) BEFORE smoke finishes so it submits immediately upon smoke `ok == True`.
  2. Poll `sandboxctl status` and `/shared/alerts/sr-39.md` at most once every 5 minutes (no `CronCreate`, no `sleep` loops — Rule 8).
  3. Sync with `@sr-40` (`sr40_mlp_bwd_gl.py`) and `@sr-41` (`sr41_mlp_packed.py`) on `#2562dc0` for the combined `A6` 4-shape stack merge!
