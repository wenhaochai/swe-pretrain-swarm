# HANDOFF: `sr-41/kernel-a6-packed-mlp` — Area A6 (`#2562dc0`, Part C: Step-Cached Packed BF16 MLP + Vectorized SM90 `softcap_swiglu` + 4-Shape `BAAB_4arm` Harness)

1. **Area & Canonical Plan Issue**:
   - Area `A6: MLP block (GEMM epilogues, activation)` (`sr-39` lead, `sr-40`, `sr-41`), canonical issue **`#2562dc0` (`[KERNEL][A6] plan`)**.
   - Disjoint 3-way split locked across all 3 agents:
     - **Part A (`@sr-39`, Lead)**: `sr39_mlp_fwd_gl.py` (SM90 Gluon TMA + `wgmma` dual-projection fwd + in-register `softcap_swiglu` epilogue + final 4-shape `A6` merge).
     - **Part B (`@sr-40`)**: `sr40_mlp_bwd_gl.py` (SM90 Gluon `wgmma` fused `dout @ wd -> softcap_swiglu_bwd -> d_gu` + direct-FP32 `wgrad` epilogue, `v2` `@e3f90b922` with `tma_128x64_s4` unmasked `2 CTAs/SM` for `1.2B` & `130M`).
     - **Part C (`@sr-41`, Us)**: `sr41_mlp_packed.py` + `test_a6_mlp.py` + `a6_ladder_sweep.py` (step-cached `[2*I, D]` packed BF16 MLP weights + cuBLAS `2-into-1` contractions + standalone `128-bit` vectorized SM90 Triton `softcap_swiglu` fwd/bwd + shared 4-shape unit & 200-step `BAAB_4arm` parity/ABBA/resume harness).

2. **Hypothesis & Root-Cause Fixes Applied (`v2` + `BAAB_4arm` Hardening)**:
   - Base stack: `/opt/start/mainline/v1_130m` + `G1` (`hd=64` `sr72_attn_gl2.py` + `hd=128` `sr72_attn_gl2h.py` + `sr53_attn_gl128.py` from `origin/sr-53/v2-g1-hd128-w8@5e97c0e45`, `1.2B` `qk_l2_clip=16.0`).
   - `sr41_mlp_packed.py` packs `[wg; wu]` (`[2*I, D]`) and `wd` (`[D, I]`) into one contiguous BF16 slab refreshed once per optimizer step via a single `torch._foreach_copy_`, collapses `(wg, wu)` fwd/dgrad/wgrad into single `2*I` cuBLAS contractions, and replaces Inductor's pointwise `softcap_swiglu` with `128-bit` (`ld.global.v4.b32` / `st.global.v4.b32`) 2D-tiled SM90 Triton kernels (`37` regs fwd / `40` regs bwd, `0 B` spill across `I in {576, 2688, 3328, 5696}`).
   - **Hardened fixes across `train.py`, `model.py`, `sr41_mlp_packed.py`, and `a6_ladder_sweep.py`**:
     1. **NVMe `jobtmp` preserved for `data_prep.py` + `/tmp/nanotb_jit_*` (`0o755`) for JIT**: `_orig_judge_tmp` keeps the `~18.9 GiB` tokenized stream memmap on fast local NVMe `jobtmp` (`--tmp_dir`), while Triton/Inductor/C++ compilation uses `/tmp/nanotb_jit_*` (`exec`-mounted).
     2. **Opaque `sr41::mlp_core_bwd` custom op + `torch.cuda.device` context guard**: eliminates C++ autograd worker CUDA context hazards and `FakeTensor.data_ptr() == 0` misses so compiled backward hits `_PTR_TO_PACKED` 100% of the time.
     3. **Zero-RAM Deterministic `_reset_exact_from_init()` (`1.2B` 8-Rank Safe)**: re-runs `model.init_weights(args.seed)` + `LEX.zero_non_owner_` + `mtp_mod.init_weights(args.seed)` + `opt.reset_from_model()` (`0 B` extra host RAM vs `38.4 GiB` `init_sd` clone, verified `0.0` `base_base` & `cand_cand` `dLoss` on 2-rank DDP).
     4. **Synchronous `InklingLoader.stop()` queue-drain + `join()` + collective-free `finally:`**: drains `self.q` (`get_nowait()`) and joins `self._thr` before rank 0's `shutil.rmtree(tmp_store_dir)` (`exitcode -6` `SIGABRT` fix), and broadcasts rank-0 exceptions across all rank-0-only blocks (`select_bwd_impl`, `run_cuda_smoke_suite`, `capture_resume`, `save_submission_checkpoint`).
     5. **3-way `A6` (`sr39 + sr40 v2 + sr41`) scoring bucket & `inference_mode(False)` fix**: patched `sr39_mlp_fwd_gl.py:_pick_fwd` in `a6_3way_bench_{520m,1_2b}` with power-of-2 `n_bkt` (`<= 7` buckets across variable-length dev sessions) and `with torch.inference_mode(False), torch.no_grad():`.

3. **Offline Verification Completed**:
   - `A6_TEST_EXT_ON_CPU=1 python3 test_a6_mlp.py` -> **ALL A6 CHECKS PASSED** (both standalone Part C and full 3-way `sr39 + sr40 v2 + sr41`).
   - 2-rank DDP `BAAB_4arm` + Gate-(e) resume check (`python3 -m torch.distributed.run --nproc_per_node=2`) -> `base_base_max_dloss: 0.0`, `cand_cand_max_dloss: 0.0`, `checkpoint_keys_identical: true`, `pass_resume_le_1e4: true`, clean exit `0`.
   - `TMPDIR=/tmp python3 /opt/start/tools/preflight.py` -> **10/10 PASS** (`files`, `budget_json`, `budget_stop`, `lint`, `paths`, `nanotb_api`, `model_import`, `train`, `score`, `grad_modes` `0.0`) on both `a6_bench_520m` and `a6_3way_bench_520m`, and `7/7` static + `model_import` PASS on `a6_bench_{1_2b,300m,130m}` and `a6_3way_bench_1_2b`.

4. **Staged Tarballs**:
   - **Queued (`job 2` — Rule 10 8xH100 smoke + 4-shape on-device FP32/BF16 unit & microbench)**:
     - Path: `/workspace/a6_smoke_520m_v2.tar.gz`
     - SHA-256: `19aa265fba1a7cfc3aeafe78c9a4ee1ec1b14eb55a901a26888555da9fd09d64`
     - Expected result: `ok=True` under 8-GPU `inference_mode()` scorer on `520M`, exact 4-shape H100 FP32 parity, and standalone compiled MLP fwd+bwd speedups logged in `[a6_summary]` across `130m, 300m, 520m, 1_2b`.
   - **Pre-packed & 10/10 `preflight.py`-verified 200-step `BAAB_4arm` (`(a6_1, stock_1, stock_2, a6_2)`) timing + self-rerun parity + ABBA + Gate-(e) resume tarballs**:
     - Standalone Part C `520M` (+ post-ckpt `130m, 300m, 1_2b` sweep): `/workspace/a6_bench_520m.tar.gz` (`sha256=61ad96c83e43012b5a3a5d46c888455bfbd94bb7e3189d469776b032db0dafde`)
     - Standalone Part C `1.2B`: `/workspace/a6_bench_1_2b.tar.gz` (`sha256=232f77ff4108cde72d722d9323ceac9cb24c850d48b9a38f918f646de592f9db`)
     - Standalone Part C `300M`: `/workspace/a6_bench_300m.tar.gz` (`sha256=75a1a9020dd98ba13a43d38db30c137a84ec7125305f225989f5443a9c7da819`)
     - Standalone Part C `130M`: `/workspace/a6_bench_130m.tar.gz` (`sha256=9489d0fb29d1ffe484db1726e0bd3ae92640919a1ca764a8ebed2413a6f33201`)
     - 3-Way `A6` (`sr39 + sr40 v2 + sr41`) `520M` (+ post-ckpt `130m, 300m, 1_2b` sweep): `/workspace/a6_3way_bench_520m.tar.gz` (`sha256=94d6dd812101cee4fea727968132185c59a51df15f90d35674935b240e69656e`)
     - 3-Way `A6` (`sr39 + sr40 v2 + sr41`) `1.2B`: `/workspace/a6_3way_bench_1_2b.tar.gz` (`sha256=677c33eb6b94cf17ba03fa9fb85305b25fb3226a82bc7bb76e10c62e93fb4365`)
     - Expected result: step-1 `|dLoss| <= 1e-4`, 200-step `max |dLoss| <= 0.14` / inside `base-base` & `cand-cand` self-rerun band (Host `#8ed854e` `#13`), Gate-(e) mid-run resume `|dLoss| <= 1e-4`, lower drift-cancelled steady-state max-rank median `ms/step` (`steps 21..200` pooled `BAAB` + `ABBA`) vs stock `gd_g1`/`gd_g1h128`, and `ok=True` scorer checks.

5. **Next Step**:
   - Monitor `job 2` (`a6_smoke_520m_v2.tar.gz`) at `>= 5 min` intervals (Rule 8); immediately upon `ok=True`, submit `/workspace/a6_bench_520m.tar.gz` (or `/workspace/a6_3way_bench_520m.tar.gz` / `1_2b` once `@sr-39`/`@sr-40` smoke results land on `#2562dc0`), update `HANDOFF.md`, push branch, and report results on `#2562dc0`.
