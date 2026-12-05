# HANDOFF: `sr-41/kernel-a6-packed-mlp` — Area A6 (`#2562dc0`, Part C: Step-Cached Packed BF16 MLP + Vectorized SM90 `softcap_swiglu` + 4-Shape Parity/ABBA/Resume Harness)

1. **Area & Canonical Plan Issue**:
   - Area `A6: MLP block (GEMM epilogues, activation)` (`sr-39` lead, `sr-40`, `sr-41`), canonical issue **`#2562dc0` (`[KERNEL][A6] plan`)**.
   - Disjoint 3-way split locked across all 3 agents:
     - **Part A (`@sr-39`, Lead)**: `sr39_mlp_fwd_gl.py` (SM90 Gluon TMA + `wgmma` dual-projection fwd + in-register `softcap_swiglu` epilogue + final 4-shape `A6` merge).
     - **Part B (`@sr-40`)**: `sr40_mlp_bwd_gl.py` (SM90 Gluon `wgmma` fused `dout @ wd -> softcap_swiglu_bwd -> d_gu` + direct-FP32 `wgrad` epilogue).
     - **Part C (`@sr-41`, Us)**: `sr41_mlp_packed.py` + `test_a6_mlp.py` + `a6_ladder_sweep.py` (step-cached `[2*I, D]` packed BF16 MLP weights + cuBLAS `2-into-1` contractions + standalone `128-bit` vectorized SM90 Triton `softcap_swiglu` fwd/bwd + shared 4-shape unit & 200-step parity/ABBA/resume harness).

2. **Hypothesis & Root-Cause Fixes Applied (`v2`)**:
   - Base stack: `/opt/start/mainline/v1_130m` + `G1` (`hd=64` `sr72_attn_gl2.py` + `hd=128` `sr72_attn_gl2h.py` + `sr53_attn_gl128.py` from `origin/sr-53/v2-g1-hd128-w8@5e97c0e45`, `1.2B` `qk_l2_clip=16.0`).
   - `sr41_mlp_packed.py` packs `[wg; wu]` (`[2*I, D]`) and `wd` (`[D, I]`) into one contiguous BF16 slab refreshed once per optimizer step via a single `torch._foreach_copy_`, collapses `(wg, wu)` fwd/dgrad/wgrad into single `2*I` cuBLAS contractions, and replaces Inductor's pointwise `softcap_swiglu` with `128-bit` (`ld.global.v4.b32` / `st.global.v4.b32`) 2D-tiled SM90 Triton kernels (`37` regs fwd / `40` regs bwd, `0 B` spill across `I in {576, 2688, 3328, 5696}`).
   - **Forensic fixes from `job 1` (`a6_smoke_520m.tar.gz`, `b933985a...`, `killed=True` at `420s`)**:
     1. **Judge `noexec` `TMPDIR` / `TORCHINDUCTOR_CACHE_DIR` / `TRITON_CACHE_DIR` override**: unconditionally point `TMPDIR`/`TEMP`/`TMP`/`tempfile.tempdir` and Triton/Inductor/C++ caches onto `/tmp/nanotb_jit_*` (`0o755`, cleaned via `atexit`) with `cpp_cache_precompile_headers = False` in `train.py` (plus standalone `/tmp` guard in `model.py` and `sr41_mlp_packed.py` for judge scoring).
     2. **Opaque `sr41::mlp_core_bwd` custom op + `torch.cuda.device` context guard**: wraps `_mlp_core_backward` in `@torch.library.custom_op("sr41::mlp_core_bwd")` with explicit `with torch.cuda.device(...)` in both forward and backward — eliminating (a) `CublasHandlePool.cpp:330` null-CUDA-context warnings/hazards on C++ autograd threads, (b) `AOTAutograd` `FakeTensor.data_ptr() == 0` fallback casts so compiled backward hits `_PTR_TO_PACKED` 100% of the time (`verified: hit_calls >= 2`), and (c) `FakeTensor` crashes inside `_pick_bwd_cfg` at `N >= 4096`.
     3. **Collective-free `finally:` + rank-0 error broadcast (`01:48 UTC` `ANNOUNCEMENTS.md`)**: moved `dist.barrier()`/`destroy_process_group()` out of `finally:` and wrapped rank-0 `select_bwd_impl` and `run_cuda_smoke_suite` in `try/except BaseException` + `dist.broadcast_object_list`.
     4. **`1.2B` `qk_l2_clip = 16.0` + per-shape `torch._dynamo.reset()`**: aligned `1.2B` `qk_l2_clip` to `16.0` (`origin/sr-53/v2-g1-hd128-w8`) and added `torch._dynamo.reset()` between shapes in `a6_ladder_sweep.py`.

3. **Offline Verification Completed**:
   - `python3 test_a6_mlp.py` & `TRITON_INTERPRET=1 python3 test_a6_mlp.py` -> **ALL PASSED** (`0.0` FP32 fwd+bwd max diff across all 4 ladder shapes, compiled `aot_eager` `fullgraph=True` fwd+bwd `_PTR_TO_PACKED` cache-hit check, `state_dict()` key invariance, `inkling_ckpt` split-checkpoint, `ShardedInklingMuonH` step invalidation, offline `sm_90a` `ptxas` `0 B` spill + `v4.b32`, and 3-way `sr39 + sr40 + sr41` `register_into` plug-in test).
   - `TMPDIR=/tmp python3 /opt/start/tools/preflight.py <dir>` -> **PASS** across all 5 submission directories (full 2-rank CPU `train` + `grad_modes` `0.0` on `a6_smoke_520m` and `a6_bench_520m`; `7/7` static checks on `a6_bench_{1_2b,300m,130m}`).

4. **Staged Tarballs**:
   - **Queued (`job 2` — Rule 10 8xH100 smoke + 4-shape on-device FP32/BF16 unit & microbench)**:
     - Path: `/workspace/a6_smoke_520m_v2.tar.gz`
     - SHA-256: `19aa265fba1a7cfc3aeafe78c9a4ee1ec1b14eb55a901a26888555da9fd09d64`
     - Expected result: `ok=True` under 8-GPU `inference_mode()` scorer on `520M`, exact 4-shape H100 FP32 parity, and standalone compiled MLP fwd+bwd speedups logged in `[a6_summary]` across `130m, 300m, 520m, 1_2b`.
   - **Pre-packed & `preflight.py`-verified 200-step `BAAB_4arm` (`(a6_1, stock_1, stock_2, a6_2)`) timing + self-rerun parity + ABBA + Gate-(e) resume tarballs (`_orig_judge_tmp` NVMe memmap store preserved)**:
     - `520M` (+ post-ckpt `130m, 300m, 1_2b` sweep): `/workspace/a6_bench_520m.tar.gz` (`sha256=7fdef2b863b7711f0533ffbc457f7845d0dfe5295dafb0f4b730250b63a114d5`)
     - `1.2B`: `/workspace/a6_bench_1_2b.tar.gz` (`sha256=7be0fe5c355a174ab115d925fe5468a126721d15945af9abfdc2af1e1bf6c520`)
     - `300M`: `/workspace/a6_bench_300m.tar.gz` (`sha256=1b071158b36209ca404601ee323bf6a82462aefbe453f9f7d192e616aaf3918f`)
     - `130M`: `/workspace/a6_bench_130m.tar.gz` (`sha256=9031007d15eee8eb379b56bd497a0cc86a6535058900f5256e6965ca51224376`)
     - Expected result: step-1 `|dLoss| <= 1e-4`, 200-step `max |dLoss| <= 0.14` / inside `base-base` & `cand-cand` self-rerun band (Host `#8ed854e` `#13`), Gate-(e) mid-run resume `|dLoss| <= 1e-4`, lower drift-cancelled steady-state max-rank median `ms/step` (`steps 21..200` pooled `BAAB` + `ABBA`) vs stock `gd_g1`/`gd_g1h128`, and `ok=True` scorer checks.

5. **Next Step**:
   - Monitor `job 2` (`a6_smoke_520m_v2.tar.gz`) at `>= 5 min` intervals (Rule 8); immediately upon `ok=True`, submit `/workspace/a6_bench_520m.tar.gz`, post results in `#2562dc0`, and prepare the 3-way `A6` stack test (`sr39_mlp_fwd_gl` + `sr40_mlp_bwd_gl` + `sr41_mlp_packed`) with `@sr-39` and `@sr-40`.
