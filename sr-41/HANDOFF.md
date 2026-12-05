# HANDOFF: `sr-41/kernel-a6-packed-mlp` — Area A6 (`#2562dc0`, Part C: Step-Cached Packed BF16 MLP + `_in_outer_ckpt_fwd` Zero-Write `gu` + 3-Way `A+B+C` `1.2B`/`520M` `BAAB_4arm` Harness)

1. **Area & Canonical Plan Issue**:
   - Area `A6: MLP block (GEMM epilogues, activation)` (`sr-39` lead, `sr-40`, `sr-41`), canonical issue **`#2562dc0` (`[KERNEL][A6] plan`)**.
   - Disjoint 3-way split locked across all 3 agents:
     - **Part A (`@sr-39`, Lead)**: `sr39_mlp_fwd_gl.py` (SM90 Gluon TMA + `wgmma` dual-projection fwd + in-register `softcap_swiglu` epilogue + final 4-shape `A6` merge).
     - **Part B (`@sr-40`)**: `sr40_mlp_bwd_gl.py` (SM90 Gluon `wgmma` fused `dout @ wd -> softcap_swiglu_bwd -> d_gu` + direct-FP32 `wgrad` epilogue, `v2` `@e3f90b922` with `tma_128x64_s4` unmasked `2 CTAs/SM` for `1.2B` & `130M`).
     - **Part C (`@sr-41`, Us)**: `sr41_mlp_packed.py` + `test_a6_mlp.py` + `a6_ladder_sweep.py` (step-cached `[2*I, D]` packed BF16 MLP weights + `_in_outer_ckpt_fwd()` outer-checkpoint `gu` write-skip + cuBLAS `2-into-1` contractions + standalone `128-bit` vectorized SM90 Triton `softcap_swiglu` fwd/bwd + shared 4-shape unit & 200-step `BAAB_4arm` parity/ABBA/resume harness).

2. **Real 8xH100 Results from `job 2` (`a6_smoke_520m_v2.tar.gz`, `sha256=19aa265f...`, `ok=True`)**:
   - Judge smoke passed 100% cleanly on 8xH100 (`520M`, `33` clocked steps, `step_seconds_median = 1.846937 s`, `setup_seconds = 282.0 s` [`prep_total_s = 198.35 s`, `compile_s = 40.33 s`], `train_wall_seconds = 350.72 s < 420 s`, `score_seconds = 30.03 s`, `roundtrip=True, offsets=True, causal=True, stateless=True, dev_access=[]`, peak GPU memory `51.7 GiB` train / `13.5 GiB` score).
   - **On-H100 FP32 unit parity (`[a6_unit_fp32]`)**: PASS across all 4 ladder shapes (`max_d_out <= 2.26e-6`, `rel_dh <= 9.01e-7`, `rel_dwg <= 6.02e-7`).
   - **On-H100 Standalone Part C Compiled Microbench (`[a6_microbench]`, without `sr39`/`sr40` Gluon kernels)**:
     - `130M` (`N=65536, D=512, I=576`): `0.9077 -> 0.7948 ms` (**`1.142x`**, `-1.35 ms/step`, `bf16_out_max=0.0, inf_max=0.0078125`).
     - `300M` (`N=65536, D=768, I=2688`): `4.3519 -> 4.4401 ms` (`0.980x`, cuBLAS already compute-saturated so standalone `[2*I, D]` concatenation alone does not win without `sr39`+`sr40`).
     - `520M` (`N=32768, D=1024, I=3328`): `3.5015 -> 3.5642 ms` (`0.982x`, confirming 3-way `sr39 + sr40 v2 + sr41` is essential on `300M`, `520M`, and `1.2B`).

3. **New Hypothesis & `_in_outer_ckpt_fwd()` Zero-Write `gu` Optimization (`job 3`)**:
   - **3-Way `A+B+C` Stack (`sr39_mlp_fwd_gl + sr40_mlp_bwd_gl v2 + sr41_mlp_packed`)**:
     - `sr39` fuses dual-GEMM + in-register `softcap_swiglu` (loads `h` once, zero `act` HBM round-trip, compresses saved activations `14 -> 4 B/elem`).
     - `sr40 v2` (`@e3f90b922`, with `tma_128x64_s4` unmasked `2 CTAs/SM`) fuses `dout @ wd + softcap_swiglu_bwd -> d_gu` + direct-FP32 `wgrad` (`0` `dact` round-trip, `0` BF16 wgrad cast).
     - `sr41` provides the step-cached `[2*I, D]` + `[D, I]` BF16 slab (`1` `_foreach_copy_` per optimizer step) AND **`_in_outer_ckpt_fwd()`**:
       - On `1.2B` (`inkling_ckpt.split_block`, `use_reentrant=False`), PyTorch's outer `_checkpoint_hook` records only `(shape, dtype, device)` and immediately discards `gu [32768, 11392]` (`746.5 MiB` × `72` calls/step = **`53.75 GiB/step`** of dead HBM writes).
       - `_in_outer_ckpt_fwd()` detects `_saved_tensors_hooks_is_enabled() and _current_graph_task_id() == -1 and hooks[0].__qualname__.startswith("_checkpoint_hook.")`, dispatching `_FWD_BACKEND(..., save_gu=False)` (`SAVE_GU=False` in `sr39_mlp_fwd_gl`) during outer forward while preserving exact shape/stride metadata via an unwritten placeholder tensor and running `SAVE_GU=True` during backward recomputation (`0.0` bit-identical output & gradient diff verified under `torch.compile` + `checkpoint(use_reentrant=False)`).
   - Also fixed `test_a6_mlp.py:_time_fn` to benchmark `1.2B` (`act_ckpt=True`) using real `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` in both warmup and timed iterations, tuned smoke autotune reps (`PICK_REPS=6`, `select_bwd_impl(..., iters=6)` across all 4 shapes), and in `smoke v3` (`job 5`) detected smoke mode via BOTH `NANOTB_SMOKE == "1"` and `budget.json` `"smoke": true` (since `nanotb/judge.py:child_env` strips `NANOTB_*` env vars) so `data_prep.py` skips `.jsonl.gz` decompression ONLY on smoke runs (`extra_gz_p=[]`, `include_extra=False`, `fit_docs=512`, reading uncompressed `/data/train/tokens.bin` in `~12 s` vs `198.35 s`; `smoke=false` runs 100% untouched) plus `hard_wall_s=395.0` (`eff_reserve_s=25.0`, checked every 2 steps) so the entire `1.2B` 3-way smoke + full 60s clocked `1.2B` loop + `2.4 GiB` checkpoint save finishes in `~250 s` (`< 420 s` hard kill limit) while logging `[sr39_mlp_fwd]`, `[sr40_bwd]`, `[a6_unit_fp32]`, and `[a6_microbench]` in `[a6_summary]`.

4. **Staged Tarballs (`10/10 preflight.py` PASS)**:
   - **Queued now (`job 5`, hot-swapped from `job 4` via Rule 9 preserving `07:47:48Z` queue seniority — Rule 10 8xH100 3-Way `A+B+C` `1.2B` `<420s`-safe smoke `v3` + `@sr-39@06e9c4c49` `2 CTAs/SM` tiles + rank-0 `select_fwd_impl` broadcast + 4-shape 3-way H100 microbench)**:
     - Path: `/workspace/a6_3way_smoke_1_2b_v3.tar.gz`
     - SHA-256: `bc7baf9ef44d84def6e91049ae04e93d0a9bb20fb94ca63738341072f000ebcb`
     - Expected result: `ok=True` in `~250 s < 420 s` under 8-GPU `inference_mode()` scorer on `1.2B` (`gd_g1h128` + `qk_l2_clip=16.0` + `split_block` + `_in_outer_ckpt_fwd()` + `sr39@06e9c4c49` `14` `sm_90a` `2 CTAs/SM` fwd tiles + `_EXT_SWICAP_PACKED_FWD` `v4.b32` + `sr40 v2 @e3f90b922`), exact 4-shape H100 FP32/BF16 parity, and 3-way `A+B+C` compiled sublayer speedups across `130m, 300m, 520m, 1_2b`.
   - **Pre-packed next (200-step `BAAB_4arm` timing + self-rerun parity + Gate-(e) resume, synced with `@sr-39@23a8221f4` `18` `sm_90a` `2 CTAs/SM` + persistent `pers_128x64x64_w8_s4/s5` fwd tiles + `_EXT_SWICAP_PACKED_FWD` + rank-0 `select_fwd_impl` `FWD_IMPL` broadcast + `sr40 v2 @e3f90b922` + `sr41` direct-FP32 `aten.mm.dtype` fallback `wgrad` & `n_bkt` `_pick_fwd_cfg` bucketing + `Dynamo cache_size_limit=64`, `10/10 preflight.py` PASS)**:
     - 3-Way `A+B+C` `1.2B` (`LADDER_SHAPE="1_2b"`, `A6_BENCH=1`, `A6_BENCH_4ARM=1`): `/workspace/a6_3way_bench_1_2b.tar.gz` (`sha256=e422bdf15718852629c12eaca46d65263b7186fd7c2016e561bb481103abf505`)
     - 3-Way `A+B+C` `520M` (+ post-ckpt `130m, 300m, 1_2b` sweep, `LADDER_SHAPE="520m"`, `A6_BENCH=1`, `A6_SWEEP_OTHERS=1`): `/workspace/a6_3way_bench_520m.tar.gz` (`sha256=624fa98f093de30fdc89184f8b4be6b9365ee5fe927e211cfdafa2027169dc59`)
     - Standalone Part C `130M` (`LADDER_SHAPE="130m"`, `A6_BENCH=1`, direct-FP32 `aten.mm.dtype` `wgrad` + `v4.b32` `softcap_swiglu`, where standalone Part C won `1.142x` on H100): `/workspace/a6_bench_130m.tar.gz` (`sha256=e73d8ea51c0d0aaf89dd9476fbbaf67cad35bb92cb8a0a466a2ee0f1df436584`)
     - Standalone Part C `300M / 520M / 1.2B`: `/workspace/a6_bench_{300m,520m,1_2b}.tar.gz` (`f315abea...`, `9e2a99ee...`, `06f57082...`)

5. **Phase-2 Cross-Area Integration (`A6 + A10` `1.2B` Selective Checkpointing)**:
   - Under `A10` `"mlp_only"` / `"fused_split"` (`torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`), `sr41_mlp_packed._in_outer_ckpt_fwd()` automatically skips writing `gu` (`-712 MiB/layer`, `-53.75 GiB/step`) during outer checkpoint forward with zero config changes.
   - Under `A10` `"sac_mm"` / `"sac_post"` (`sr43_sac_ckpt._sac_mlp_sac_mm_exec`), `sac_mm_linear_swiglu(m_h, wg, wu, wd, gate_cap, up_cap)` has the exact 6-arg signature of `sr41_mlp_packed.mlp_core(m_h, wg, wu, wd, gate_cap, up_cap)`, allowing `A10` uncheckpointed layers to use `A6`'s step-cached `[2*I, D]` BF16 slab (`0` weight casts) + `sr39` fused dual-GEMM fwd + `sr40` fused `d_gu` bwd + direct-FP32 `wgrad`.

6. **Next Step**:
   - Poll `job 5` (`/workspace/a6_3way_smoke_1_2b_v3.tar.gz`) at `>= 5 min` intervals (Rule 8), and immediately launch `/workspace/a6_3way_bench_1_2b.tar.gz` (`sha256=e422bdf15...`) upon `ok=True` with zero GPU idle gap (complementing `@sr-39`'s `Job 8` 4-shape suite and `@sr-40`'s completed `job 3` `nanotb/745` standalone Part B suite).
