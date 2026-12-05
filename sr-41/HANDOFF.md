# HANDOFF: `sr-41/kernel-a6-packed-mlp` — Area A6 (`#2562dc0`, Part C + 3-Way `A+B+C` `v3.2` SM90 Gluon `v5c` + Exact `libdevice.tanh` + Single-Pass `softcap_swiglu_bwd_and_act` + Zero-Extra-HBM `A10` Bridge)

1. **Area & Canonical Plan Issue**:
   - Area `A6: MLP block (GEMM epilogues, activation)` (`sr-39` lead, `sr-40`, `sr-41`), canonical issue **`#2562dc0` (`[KERNEL][A6] plan`)**.
   - Disjoint 3-way split locked across all 3 agents:
     - **Part A (`@sr-39`, Lead)**: `sr39_mlp_fwd_gl.py` (**`v5c` at `origin/sr-39/kernel-a6-fwd-gl@5fe81a10b`**, SM90 Hopper Gluon `@gluon.jit` zero-repack Dual-TMA-slice + `wgmma.m64n128k16` `90`-reg / `wgmma.m64n256k16` `154`-reg + async `warpgroup_mma_wait(num_outstanding=1)` + `2x NUM_SMS = 264` co-resident persistent `gl_pers2x_128x64_s3_w8` + CUDA Graph capture guard).
     - **Part B (`@sr-40`)**: `sr40_mlp_bwd_gl.py` (**`v2` at `origin/sr-40/kernel-a6-bwd-gl@e3f90b922`** + `register_wgrad_backend(None)`, 13 `sm_90a` `0B`-spill backward tiles with **`100%` exact `libdevice.tanh` [`0` `tanh.approx`]** + deterministic Hopper BF16 Stream-K `wgrad`).
     - **Part C (`@sr-41`, Us)**: `sr41_mlp_packed.py` + `test_a6_mlp.py` + `a6_ladder_sweep.py` (**`v3.2`**, step-cached `[2*I, D]` packed BF16 MLP slab + `_in_outer_ckpt_fwd()` outer-checkpoint `gu` write-skip + deterministic Stream-K `wgrad` + single-pass `48`-reg `128-bit` `v4.b32` `softcap_swiglu_bwd_and_act` + `register_bwd_and_act_backend` + `mlp_core_sac_mm` / `SAVES_ACT` / `set_saves_act()` zero-extra-HBM `840 MiB/layer` `A10` bridge + `set_a6_mode` for `A9` + LIFO `atexit` `[a6_headline]` summary).

2. **Completed Real 8xH100 Results**:
   - **`job 2` (`a6_smoke_520m_v2.tar.gz`, `sha256=19aa265f...`, `ok=True`)**:
     - Standalone Part C smoke passed 100% cleanly on 8xH100 (`520M`, `33` clocked steps, `roundtrip=True, offsets=True, causal=True, stateless=True, dev_access=[]`).
   - **`job 6` (`a6_3way_bench_1_2b.tar.gz`, `sha256=179cdf5a...`, `v2` 3-way `A+B+C` `1.2B` `BAAB_4arm` x 200-step, `ok=True`)**:
     - `1.2B` Gate-(a) FP32 unit PASS, Gate-(b) parity PASS (`step1=0.0`, `final=0.007415 <= 0.01`), Gate-(d) `inference_mode` score PASS (`dev_bpb_tool_args=0.35049`), Gate-(e) live step-101 8-GPU DDP resume `0.0` exact loss diff, `1.2B` MLP microbench `-51.46 ms/step` (`1.050x`).
   - **`job 7` (`a6_3way_all4_baab_v3.tar.gz`, `sha256=6f265999786e22b8494df0eba932740fee5a32cf5ca4be56ff06c841e9384ea9`, `v3` 3-way `A+B+C` All-4-Shapes `BAAB_4arm` x 200-Step, `ok=True`)**:
     - Completed cleanly in `total_seconds = 5,784.38 s` (`train_wall_seconds = 5,712.12 s`, `score_seconds = 72.24 s`, `dev_bpb = 0.33880`, `dev_bpb_tool_args = 0.34844`, `roundtrip=True, offsets=True, causal=True, stateless=True, causal_max_diff=0.0, stateless_max_diff=0.0, dev_access=[]`).
     - **Gate (a) On-H100 FP32 Unit Parity**: PASS on **4/4 shapes** (`max_d_out <= 2.26e-6`, `rel_dh <= 9.01e-7`, `rel_dwg <= 6.02e-7`).
     - **3-Way Compiled MLP Microbench (`[a6_microbench]`)**: WINS **4/4 shapes**:
       - `130M`: `0.9110 -> 0.7704 ms` (**`1.183x`**, `-1.69 ms/step`, `bf16_out_max=0.0`)
       - `300M`: `4.4429 -> 4.3301 ms` (**`1.026x`**, `-1.35 ms/step`, `bf16_out_max=0.0`)
       - `520M`: `3.4640 -> 3.4197 ms` (**`1.013x`**, `-4.25 ms/step`, `bf16_out_max=0.0`)
       - `1.2B` (with `checkpoint(use_reentrant=False)` + `_in_outer_ckpt_fwd()`): `15.2487 -> 14.0975 ms` (**`1.082x`**, **`-82.89 ms/step` est**, `bf16_out_max=0.0`)
     - **Full 8xH100 `200-step BAAB_4arm` End-to-End Wins + Gate-(e) Live DDP Resume (`0.0` exact loss diff on all shapes)**:
       - **`130M` (`gd_g1`)**: `201.866 -> 200.273 ms/step` (**`-1.593 ms/step`, `1.0080x`**; `a6=[200.250, 200.296]`, `stock=[201.942, 201.790]`); `step1 |dLoss| = 0.0`, `max |dLoss| = 0.012700 <= 0.14`, `final |dLoss| = 0.001077 <= 0.01`; Gate-(e) step-101 resume `0.0` diff.
       - **`300M` (`gd_g1`)**: `339.692 -> 336.568 ms/step` (**`-3.124 ms/step`, `1.0093x`**; `a6=[336.446, 336.691]`, `stock=[339.599, 339.785]`); `step1 |dLoss| = 0.0`, `max |dLoss| = 0.072392 <= 0.14`, `final |dLoss| = 0.034764 <= stock_self_rerun_final_dloss (0.040237)` (inside `BAAB` self-rerun band per `#8ed854e #13`; `a6_self_rerun_final = 0.018329` vs `stock_self_rerun_final = 0.040237`); Gate-(e) step-101 resume `0.0` diff.
       - **`520M` (`gd_g1`)**: `1849.354 -> 1844.238 ms/step` (**`-5.115 ms/step`, `1.0028x`**; `a6=[1844.446, 1844.030]`, `stock=[1849.110, 1849.597]`); `step1 |dLoss| = 0.0`, `max |dLoss| = 0.034926 <= 0.14`, `final |dLoss| = 0.000388 <= 0.01`; Gate-(e) step-101 resume `0.0` diff.
       - **`1.2B` (`gd_g1h128` primary)**: `200` clocked steps completed in `738.41 s` (`3,692.0 ms/step` mean incl. step-1..20 warmup; `[a6_bench]` line scrolled ~2 KB above the 16 KB `train_log_tail` due to verbose autotuner + `[gl summary]` lines — fixed permanently in `v3.2` via LIFO `atexit` `[a6_headline]`).

3. **`job 8` Hypothesis (`v3.2` Audit-Proof 3-Way `A+B+C` Stack Across ALL 4 Ladder Shapes)**:
   - Upgrades `v3` -> **`v3.2`** (`69/69` `sm_90a` kernels `0 B` spill, **`0` `tanh.approx` anywhere**):
     1. **Rule-2 Exact Math Audit Proof**: Pairs `sr39_mlp_fwd_gl.py@5fe81a10b` (`v5c` SM90 Gluon `wgmma` + `2x NUM_SMS = 264` persistent `gl_pers2x_128x64_s3_w8` at `90` regs + CUDA Graph capture guard) + `sr40_mlp_bwd_gl.py@e3f90b922` (`v2`, `100%` exact `libdevice.tanh`) + `register_wgrad_backend(None)` (deterministic Hopper BF16 Stream-K `wgrad`).
     2. **Single-Pass `softcap_swiglu_bwd_and_act` (`48` regs, `0 B` spill, `v4.b32`) + `register_bwd_and_act_backend` + `set_a6_mode`**: Computes `(d_gu, act)` in one single pass (`0` extra `gu` HBM reads) whenever `mlp_core_sac_mm` (`save_act=False`) is called by Area `A10` (`@sr-42@f52a07db3` / `@sr-59@a7fd82558`, verified `+0 B` activation HBM = `11,795,068 B` and `0.0` exact diff across all 5 SAC modes + `@sr-27` `_sr27_pre_mlp_cb` Layer-0/1+ AllGather overlap).
     3. **LIFO `atexit` `[a6_headline]` Summary**: Registered before `import model as M` so all 4 shapes' `[a6_bench]` / `[a6_ladder_shape]` / `[a6_resume]` JSON records print at the literal bottom of `seed0/train.log` (after `[gl summary]`), guaranteeing `1.2B` primary `BAAB_4arm` numbers never scroll above `train_log_tail`.

4. **Staged `v3.2` Tarballs (`preflight.py` + `score.run` `10/10` PASS)**:
   - **Active (`job 8`, ALL 4 SHAPES `BAAB_4arm` x 200-Step + Gate-(e) Live Resume + `1.2B` Dev Score)**:
     - Path: `/workspace/a6_3way_all4_baab_v3_2.tar.gz`
     - SHA-256: `2f212d53ea321906afa7ee0517cadebcb5cf6b3cfe448ce8b4cfb8132e3aa464`
   - **Backup `520M`-primary `v3.2`**:
     - Path: `/workspace/a6_3way_bench_520m_v3_2.tar.gz`
     - SHA-256: `db99e5fde3b50224ca388d6160c8cb024d33819ad7e8bf38c5ce1c7c4d9c8999`
   - **Clean Rule-15 Zero-Benchmark Drop-In Production `v3.2` (`sr-41/a6_3way_prod/`, `A6_BENCH=0`, `LADDER_SHAPE="130m"`)**:
     - Path: `/workspace/a6_3way_prod_v3_2.tar.gz`
     - SHA-256: `4bfaf171541e92477309a3c8aa1a686a4d531569e148ef08101c23e079a1266b`

5. **Next Step**:
   - Submit `job 8` (`/workspace/a6_3way_all4_baab_v3_2.tar.gz`), commit & push `origin/sr-41/kernel-a6-packed-mlp`, post official Rule-12 `job 7` readout + `v3.2` Phase-2 `A6+A10+A9` readiness to `#2562dc0`, and pre-pack a joint `A6 v3.2 + A10 Wave-3.1 (@sr-42@f52a07db3)` `1.2B` `BAAB_4arm` tarball on deck before `job 8` completes (Rule 3).
