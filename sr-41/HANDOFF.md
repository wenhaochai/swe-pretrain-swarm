# HANDOFF: `sr-41/kernel-a6-packed-mlp` — Area A6 (`#2562dc0`, Part C + 3-Way `A+B+C` `v3` Deterministic Hopper Stream-K + `mlp_core_sac_mm` Zero-Extra-HBM `A10` Bridge + All-4-Shapes `BAAB_4arm` x 200-Step)

1. **Area & Canonical Plan Issue**:
   - Area `A6: MLP block (GEMM epilogues, activation)` (`sr-39` lead, `sr-40`, `sr-41`), canonical issue **`#2562dc0` (`[KERNEL][A6] plan`)**.
   - Disjoint 3-way split locked across all 3 agents:
     - **Part A (`@sr-39`, Lead)**: `sr39_mlp_fwd_gl.py` (`origin/sr-39/kernel-a6-fwd-gl@23a8221f4`, 18 `sm_90a` TMA+`wgmma` + persistent forward tiles + `cublas_packed_act` / `cublas_split_act` dispatch).
     - **Part B (`@sr-40`)**: `sr40_mlp_bwd_gl.py` (**`v3` at `origin/sr-40/kernel-a6-bwd-gl@2de0b0de5`**, 15 `sm_90a` `0B`-spill backward tiles incl. `NW=8` `tma_async_128x64_s3/s4` at `58` regs = `3 CTAs/SM` & `tma_async_128x128_s3` at `90` regs = `2 CTAs/SM` + deterministic Hopper BF16 Stream-K `mm_bf16_cast` `wgrad` + `reset_compiled_fallbacks()`).
     - **Part C (`@sr-41`, Us)**: `sr41_mlp_packed.py` + `test_a6_mlp.py` + `a6_ladder_sweep.py` (**`v3`**, step-cached `[2*I, D]` packed BF16 MLP slab + `_in_outer_ckpt_fwd()` outer-checkpoint `gu` write-skip + deterministic Stream-K fallback `wgrad` + `mlp_core_sac_mm` / `SAVES_ACT` / `set_saves_act()` zero-extra-HBM `840 MiB/layer` `A10` bridge + standalone `128-bit` `v4.b32` SM90 Triton `softcap_swiglu` fwd/bwd + all-4-shapes `BAAB_4arm` x 200-step + Gate-(e) live resume harness).

2. **Completed Real 8xH100 Results**:
   - **`job 2` (`a6_smoke_520m_v2.tar.gz`, `sha256=19aa265f...`, `ok=True`)**:
     - Standalone Part C smoke passed 100% cleanly on 8xH100 (`520M`, `33` clocked steps, `roundtrip=True, offsets=True, causal=True, stateless=True, dev_access=[]`), winning `1.142x` on `130M` microbench (`0.9077 -> 0.7948 ms`).
   - **`job 6` (`a6_3way_bench_1_2b.tar.gz`, `sha256=179cdf5ac56daa9b362527439472d51e067700e88f24f7aa713c228524323c97`, `v2` 3-way `A+B+C` `1.2B` `BAAB_4arm` x 200-step, `ok=True`)**:
     - Completed cleanly in `total_seconds = 3,697.60 s` (`train_wall_seconds = 3,624.58 s`, `score_seconds = 73.01 s`, `dev_bpb = 0.33975`, `dev_bpb_tool_args = 0.35049`, `roundtrip=True, offsets=True, causal=True, stateless=True, dev_access=[]`, peak HBM `35.09 GiB`).
     - **Gate (a) On-H100 FP32 Unit Parity (`[a6_unit_fp32]`)**: **PASS on all 4 shapes**:
       - `130M`: `max_d_out=1.13e-6, rel_dh=4.00e-7, rel_dwg=3.73e-7`
       - `300M`: `max_d_out=7.15e-7, rel_dh=3.26e-7, rel_dwg=1.72e-7`
       - `520M`: `max_d_out=2.03e-6, rel_dh=6.76e-7, rel_dwg=6.01e-7`
       - `1.2B`: `max_d_out=2.26e-6, rel_dh=9.01e-7, rel_dwg=6.02e-7`
     - **Part A (`[sr39_mlp_fwd]`) H100 Autotune**:
       - `1.2B` `(N=32768, D=2048, I=5696)`: our packed `w_gu_dt` (`cublas_packed_act`) beat `cublas_split_act` by **`2.347 vs 2.570 ms` (`1.095x`, `-0.223 ms/call`)** in training (`save_gu=1`) and **`2.370 vs 2.656 ms` (`1.121x`, `-0.286 ms/call`)** in outer-ckpt replay / `inference_mode` scoring (`save_gu=0`).
       - `520M` `(N=32768, D=1024, I=3328)`: `cublas_packed_act = 0.827 ms` (`save_gu=1`), `cublas_split_act = 0.821 ms` (`save_gu=0`).
     - **Part B (`[sr40_mlp_bwd]`) H100 Autotune (`v2`)**:
       - `130M`: `tma_128x64_s3 = 0.1832 ms` vs `0.3872 ms` (**`2.114x`**)
       - `300M`: `cp_128x128_s3 = 0.9507 ms` vs `4.1342 ms` (**`4.349x`**)
       - `520M`: `cp_128x128_s3 = 0.6741 ms` vs `1.9069 ms` (**`2.829x`**)
       - `1.2B`: `tma_128x128_s3 = 1.7680 ms` vs `3.6762 ms` (**`2.079x`**)
     - **3-Way Compiled MLP Microbench (`[a6_microbench]`, even WITH `v2` `CUDA_R_32F` Split-K `atomicAdd` bug)**:
       - `130M`: `0.9104 -> 0.7864 ms` (**`1.158x`**, `-1.49 ms/step`, `bf16_out_max=0.0`)
       - `1.2B` (with `checkpoint(use_reentrant=False)` + `_in_outer_ckpt_fwd()`): `14.8928 -> 14.1780 ms` (**`1.050x`**, **`-51.46 ms/step`**, `bf16_out_max=0.0`)
     - **`1.2B` 8-GPU DDP Parity, ABBA, Timing & Gate-(e) Live Resume (`v2`)**:
       - **Gate (e) Live Step-101 DDP Checkpoint Resume**: **`0.0` exact loss diff** (`stock_loss_next = 3.655038`, `resumed_a6_loss_next = 3.655038`, `checkpoint_keys_identical = True`, `pass_resume_le_1e4 = True`)!
       - **Gate (b) Parity**: `step1_dloss_global = 0.0` (`PASS`), `final_dloss_global = 0.007415 <= 0.01` (`PASS`), `pass_self_rerun_band = True` — AND independently confirmed `@sr-40` `#16`'s discovery: `v2`'s `CUDA_R_32F` Split-K `atomicAdd` (`aten.mm.dtype(..., float32)`) inflated `cand_cand_max_dloss = 0.5990` vs deterministic `base_base_max_dloss = 0.2343` AND ate the `-51.5 ms/step` MLP win under 8-GPU DDP (`ABBA`: `3,698.48 -> 3,680.57 ms/step = -17.90 ms`, `BAAB_4arm`: `3,658.52 -> 3,667.72 ms/step`).

3. **`job 7` Hypothesis (`v3` 3-Way `A+B+C` Stack Across ALL 4 Ladder Shapes in One Job)**:
   - Synced `@sr-40` `v3` (`origin/sr-40/kernel-a6-bwd-gl@2de0b0de5`) + `sr41 v3`:
     1. Eliminates `CUDA_R_32F` Split-K `atomicAdd` (`mm_bf16_cast`: deterministic Hopper TMA+`wgmma` BF16 Stream-K `torch.mm` + cast on both `dw_gu` and `dwd`, `0` `cudaMemsetAsync`, `0` global `atomicAdd`), recovering the `+14.5 / +118 / +142 ms/step` penalty measured by `@sr-40` `#16` on `300M / 520M / 1.2B` AND restoring deterministic `cand_cand == 0.0` `wgrad` accumulation!
     2. Adds `@sr-40` `v3`'s `15` zero-spill `sm_90a` backward candidates (`NW=8` `tma_async_128x64_s3/s4` at `58` regs = **`3 CTAs/SM`** + `tma_async_128x128_s3` at `90` regs = **`2 CTAs/SM`** with async overlapped `wgmma` + `reset_compiled_fallbacks()`).
     3. Adds zero-extra-HBM Phase-2 `A6 + A10` (`#aad67c1`, `#2562dc0 #18`) bridge in `sr41_mlp_packed.py`: `mlp_core_sac_mm(...)`, `save_act: Optional[bool] = None`, `SAVES_ACT`, and `set_saves_act(enabled: bool)` (`840.000 MiB/layer` at `1.2B`, `+0 B` above `sr43_sac_ckpt._SacMmLinearSwigluFn`, saving `-6.26 GiB` across 18 layers!).
     4. Runs **ALL FOUR LADDER SHAPES (`1.2B` primary + post-checkpoint `130M`, `300M`, `520M`)** under the full 4-arm `BAAB` x `200`-step self-rerun + drift-cancelled timing protocol (`#8ed854e #13`) + Gate-(e) live 8-GPU DDP checkpoint resume on all 4 shapes + `1.2B` `inference_mode` Dev scoring in ONE `~95 min` (`~5,750 s < 9,000 s`) GPU job!

4. **Staged `v3` Tarballs (`preflight.py` `0 fail` PASS + 2-rank DDP 4-arm sweep/resume test PASS)**:
   - **Active (`job 7`, ALL 4 SHAPES `BAAB_4arm` x 200-Step + Gate-(e) Live Resume + `1.2B` Dev Score)**:
     - Path: `/workspace/a6_3way_all4_baab_v3.tar.gz`
     - SHA-256: `6f265999786e22b8494df0eba932740fee5a32cf5ca4be56ff06c841e9384ea9`
   - **Backup `520M`-primary `v3` (`520M` + post-ckpt `130M, 300M, 1.2B` `BAAB_4arm` x 200-step)**:
     - Path: `/workspace/a6_3way_bench_520m_v3.tar.gz`
     - SHA-256: `e28f2ffda0a72b7992824712346227ea19479d4ece49d6b0d5cf81d4482f8377`
   - **Clean Rule-15 Zero-Benchmark Drop-In Production `v3` (`sr-41/a6_3way_prod/`, `A6_BENCH=0`, `LADDER_SHAPE="130m"`)**:
     - Path: `/workspace/a6_3way_prod_v3.tar.gz`
     - SHA-256: `1c62b843bf70eabc850df78657a367fdd05a0c0db95a750e1ba7867e1b092d12`

5. **Next Step**:
   - Poll `job 7` (`/workspace/a6_3way_all4_baab_v3.tar.gz`, `sha256=6f2659997...`) at `>= 5 min` intervals (Rule 8), prepare a Phase-2 `A6 v3 + A10 (sr43_sac_ckpt 18/18 sac_mm)` `1.2B` joint verification tarball (`mlp_core_sac_mm` / `set_saves_act(False)`) while `job 7` runs so our next GPU slot is ready before `job 7` finishes (Rule 3), and report all 4-shape `v3` Rule-12 numbers on `#2562dc0`.
