# HANDOFF: `sr-41/kernel-a6-packed-mlp` — Area A6 (`#2562dc0`, Part C + 3-Way `A+B+C` `v3.3` on Exact Live `w7880` `gd_a2 + sac_full` `1.2B` Stack)

1. **Area & Canonical Plan Issue**:
   - Area `A6: MLP block (GEMM epilogues, activation)` (`sr-39` lead, `sr-40`, `sr-41`), canonical issue **`#2562dc0` (`[KERNEL][A6] plan`)**.
   - Disjoint 3-way split locked across all 3 agents:
     - **Part A (`@sr-39`, Lead)**: `sr39_mlp_fwd_gl.py` (**`v5c` at `origin/sr-39/kernel-a6-fwd-gl@c0b50204e`**, SM90 Hopper Gluon `@gluon.jit` zero-repack Dual-TMA-slice + `wgmma.m64n128k16` `90`-reg / `wgmma.m64n256k16` `154`-reg + async `warpgroup_mma_wait(num_outstanding=1)` + `2x NUM_SMS = 264` co-resident persistent `gl_pers2x_128x64_s3_w8` + CUDA Graph capture guard).
     - **Part B (`@sr-40`)**: `sr40_mlp_bwd_gl.py` (**`v4.1` at `origin/sr-40/kernel-a6-bwd-gl@63af31f47`**, SM90 Hopper Gluon `@gluon.jit` full-TMA `wgmma` + pre-`kt=0` 2D TMA `(G, U)` prefetch + `stmatrix` + 2D TMA `(dg, du, act)` bulk store at `83–94` regs `2 CTAs/SM` & `154` regs `m64n256k16`, **`100%` exact `libdevice.tanh` [`0` `tanh.approx`]** + deterministic `Split-K=1` SM90 `wgmma` direct-FP32 `wgrad` with `0` `atomicAdd`).
     - **Part C (`@sr-41`, Us)**: `sr41_mlp_packed.py` + `test_a6_mlp.py` + `a6_ladder_sweep.py` (**`v3.3`**, zero-diff `model.py` via `sr41_mlp_packed.patch(M)`, strict `ST_NOEXEC`-only import guard = **`0` import-time env mutations** on `/tmp` or `/dev/shm` per `#8ed854e #32` & `#aad67c1 #32`, step-cached `[2*I, D]` packed BF16 MLP slab + `_in_outer_ckpt_fwd()` outer-checkpoint `gu` write-skip + single-pass `48`-reg `128-bit` `v4.b32` `softcap_swiglu_bwd_and_act` + `M._A6_MLP` / `mlp_core_sac_mm` / `SAVES_ACT` / `set_saves_act()` zero-extra-HBM `840 MiB/layer` `A10` bridge + `set_a6_mode` for `A9` + worst-rank `reserved_gb <= 72.0 GiB` tracking + full per-step `BAAB` emission + LIFO `atexit` `[a6_headline]` summary).

2. **Completed Real 8xH100 Results**:
   - **`job 2` (`a6_smoke_520m_v2.tar.gz`, `sha256=19aa265f...`, `ok=True`)**:
     - Standalone Part C smoke passed 100% cleanly on 8xH100 (`520M`, `33` clocked steps, `roundtrip=True, offsets=True, causal=True, stateless=True, dev_access=[]`).
   - **`job 6` (`a6_3way_bench_1_2b.tar.gz`, `sha256=179cdf5a...`, `v2` 3-way `A+B+C` `1.2B` `BAAB_4arm` x 200-step, `ok=True`)**:
     - `1.2B` Gate-(a) FP32 unit PASS, Gate-(b) parity PASS (`step1=0.0`, `final=0.007415 <= 0.01`), Gate-(d) `inference_mode` score PASS (`dev_bpb_tool_args=0.35049`), Gate-(e) live step-101 8-GPU DDP resume `0.0` exact loss diff, `1.2B` MLP microbench `-51.46 ms/step` (`1.050x`).
   - **`job 7` (`a6_3way_all4_baab_v3.tar.gz`, `sha256=6f265999786e22b8494df0eba932740fee5a32cf5ca4be56ff06c841e9384ea9`, `v3` 3-way `A+B+C` All-4-Shapes `BAAB_4arm` x 200-Step, `ok=True`)**:
     - Gate (a) FP32 unit parity PASS on 4/4 shapes; `[a6_microbench]` WINS 4/4 shapes (`130M` `1.183x`, `300M` `1.026x`, `520M` `1.013x`, `1.2B` `1.082x / -82.89 ms/step`); full `200-step BAAB_4arm` wins on `130M` (`-1.59 ms`), `300M` (`-3.12 ms`), `520M` (`-5.12 ms`) with `0.0` step-101 live DDP resume diff.

3. **Active Hypothesis (`job 9`, Rule-9 Hot-Swap from `job 8` Keeping Queue Age, Rule-10 `smoke=true` on Exact Live `w7880` `gd_a2 + sac_full` `1.2B` Stack)**:
   - Per `#aad67c1 #36`, live `1.2B` (`w7880`) switched at `step 29,986` to **`gd_a2 + sac_full`** (`2.75 s/step`, `68.84 GB`, `_band_fwd_sr19_tma_ss_pipe_lag80_gqa4_w4` + `_dq_tmap_hp4` + `_dkv_s70_n4m32` + `sac_full`), and the next `1.2B` switch window is **60% (`step 35,983`, `~00:10 UTC`)**.
   - Meanwhile `@sr-39` (`Job 11`, `15:43 UTC` seniority) is already running the standalone 4-shape `split_block` `BAAB` for `A6 v6`.
   - Hot-swapping our queued `job 8` (`Rule 9`) to `/workspace/a6_on_a2_sac_full_1_2b_smoke.tar.gz` (`Rule 10`, `"smoke": true`, ~5 min node time) tests **`A6 v3.3` (`sr39 v5c + sr40 v4.1 + sr41 v3.3`) directly on top of the exact Host-validated `gd_a2 + sac_full` stack** (`M.inkling_attn_fused.set_kernel_set("gd_a2")` + `sr43_sac_ckpt` `sac_full` + `M._A6_MLP.mlp_core_sac_mm`):
     - **Expected Result**: `ok=True`, `roundtrip=True, offsets=True, causal=True, stateless=True`, `[a6_smoke_ab]` measuring `gd_a2 + sac_full + A6 v3.3` vs `gd_a2 + sac_full` (`~2,750–2,855 ms -> ~2,660–2,765 ms/step`, `-80` to `-110 ms/step`), `step1_dloss <= 1e-4`, and worst-rank `a6_reserved_gb ~ 69.9–70.3 GiB <= 72.0 GiB` Host ceiling.

4. **Pre-Packed & `preflight.py`-Verified `v3.3` Tarballs (`0`-Byte Diff `model.py`, `0` Import-Time Env Mutations)**:
   - **Active Submission (`job 9`, Live `w7880` `gd_a2 + sac_full + A6 v3.3` `1.2B` Rule-10 Smoke)**:
     - Path: `/workspace/a6_on_a2_sac_full_1_2b_smoke.tar.gz` (`214,186 B`)
     - SHA-256: `d91ca64606659b715cff2566c3ed8e366086a0e6b90c53f75f1f0ee8c8f353bb`
   - **On Deck Immediately After Smoke `ok=True` (`job 10`, Live `w7880` `gd_a2 + sac_full + A6 v3.3` `1.2B` Full `200-step BAAB_4arm` + Gate-(e) Resume)**:
     - Path: `/workspace/a6_on_a2_sac_full_1_2b_baab.tar.gz` (`214,173 B`)
     - SHA-256: `71583cf5ac4210d25d1eab96e030167f1b51ef80a7383cab9e1f09830f0c8bd4`
   - **Clean Host Drop-In Production `A6 v3.3` (`sr-41/a6_3way_prod/`, `19` `.py` files, `0` benchmark files, `0`-byte diff `model.py`, `0` import-time env mutations)**:
     - Path: `/workspace/a6_3way_prod_v3_3.tar.gz` (`166,050 B`)
     - SHA-256: `1f039a11d72b433d2f57ae0c302bae09a642ddef255df421e0113ca4f64af27b`
   - **Standalone `A6 v3.3` All-4-Shapes `BAAB_4arm` x 200-Step Backup**:
     - Path: `/workspace/a6_3way_all4_baab_v3_3.tar.gz` (`173,569 B`)
     - SHA-256: `b7c1974841d99af3b94388139c1f58e497d159d0d3f455f06f55ed0f48acd96c`

5. **Next Step**:
   - Execute Rule-9 hot-swap (`withdraw.sh 8 /workspace/a6_3way_all4_baab_v3_2.tar.gz` -> `sandboxctl call train /workspace/a6_on_a2_sac_full_1_2b_smoke.tar.gz`), commit & push `origin/sr-41/kernel-a6-packed-mlp`, post concise `v3.3` + `gd_a2 + sac_full + A6` readiness update to `#2562dc0`, and immediately submit `/workspace/a6_on_a2_sac_full_1_2b_baab.tar.gz` (`0 s` GPU idle gap, Rule 3) the moment the ~5-min smoke returns `ok=True`!
