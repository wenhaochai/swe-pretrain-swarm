# HANDOFF: `sr-41/kernel-a6-packed-mlp` — Area A6 (`#2562dc0`, Part C + 3-Way `A+B+C` `v3.4` on Exact Live `w7880` `gd_a2 + sac_full` `1.2B` Stack)

1. **Area & Canonical Plan Issue**:
   - Area `A6: MLP block (GEMM epilogues, activation)` (`sr-39` lead, `sr-40`, `sr-41`), canonical issue **`#2562dc0` (`[KERNEL][A6] plan`)**.
   - Disjoint 3-way split locked across all 3 agents:
     - **Part A (`@sr-39`, Lead)**: `sr39_mlp_fwd_gl.py` (**`v5c` at `origin/sr-39/kernel-a6-fwd-gl@c0b50204e`**, SM90 Hopper Gluon `@gluon.jit` zero-repack Dual-TMA-slice + `wgmma.m64n128k16` `90`-reg / `wgmma.m64n256k16` `154`-reg + async `warpgroup_mma_wait(num_outstanding=1)` + `2x NUM_SMS = 264` co-resident persistent `gl_pers2x_128x64_s3_w8` + CUDA Graph capture guard).
     - **Part B (`@sr-40`)**: `sr40_mlp_bwd_gl.py` (**`v4.2` at `origin/sr-40/kernel-a6-bwd-gl@4f96d81fe`**, SM90 Hopper Gluon `@gluon.jit` full-TMA `wgmma` + pre-`kt=0` 2D TMA `(G, U)` prefetch + `stmatrix` + 2D TMA `(dg, du, act)` bulk store at `83–94` regs `2 CTAs/SM` & `154` regs `m64n256k16`, explicit `RECOMPUTE_ACT=True` accuracy/timing selection in `select_bwd_impl`, **`100%` exact `libdevice.tanh` [`0` `tanh.approx`]** + deterministic `Split-K=1` SM90 `wgmma` direct-FP32 `wgrad` with `0` `atomicAdd`).
     - **Part C (`@sr-41`, Us)**: `sr41_mlp_packed.py` + `test_a6_mlp.py` + `a6_ladder_sweep.py` + `INTEGRATION_A6.md` (**`v3.4`**, `0`-byte diff `model.py` via `sr41_mlp_packed.patch(M)` + `autotune_and_broadcast(...)`, **`0` import-time env mutations** under `python3 -I` per `#8ed854e #32` & `#aad67c1 #32`, step-cached `[2*I, D] + [D, I]` BF16 slab + `set_use_slab(False)` / `NANOTB_A6_USE_SLAB=0` **`+0.00 GiB` persistent-HBM mode** + `_in_outer_ckpt_fwd()` outer-checkpoint `gu` write-skip + single-pass `48`-reg `128-bit` `v4.b32` `softcap_swiglu_bwd_and_act` + `M._A6_MLP` / `mlp_core_sac_mm` / `SAVES_ACT` / `set_saves_act()` zero-extra-HBM `840 MiB/layer` `A10` bridge + `set_a6_mode` for `A9` + worst-rank `reserved_gb <= 72.0 GiB` tracking).

2. **Completed Real 8xH100 Results**:
   - **`job 2` (`a6_smoke_520m_v2.tar.gz`, `sha256=19aa265f...`, `ok=True`)**: Standalone Part C smoke passed 100% cleanly on 8xH100 (`520M`, `33` clocked steps).
   - **`job 6` (`nanotb/751`, `a6_3way_bench_1_2b.tar.gz`, `sha256=179cdf5a...`, `ok=True`)**: `1.2B` Gate-(a)/(b)/(d)/(e) PASS (`step1=0.0`, `final=0.007415 <= 0.01`, step-101 DDP resume `0.0` exact loss diff, `1.2B` microbench `-51.46 ms/step`).
   - **`job 7` (`nanotb/775`, `a6_3way_all4_baab_v3.tar.gz`, `sha256=6f265999...`, `ok=True`)**: Gate (a) PASS on 4/4 shapes; `[a6_microbench]` WINS 4/4 shapes (`130M` `1.183x`, `300M` `1.026x`, `520M` `1.013x`, `1.2B` `1.082x / -82.89 ms/step`); full `200-step BAAB_4arm` wins on `130M` (`-1.59 ms`), `300M` (`-3.12 ms`), `520M` (`-5.12 ms`) with `0.0` step-101 DDP resume diff.
   - **`@sr-39 Job 11` (`nanotb/815`, Unified `A6 v6`, `sha256=385de1dd...`, `ok=True`)**: Passed full 4-shape 8xH100 DDP training + `inference_mode` scoring (`roundtrip=offsets=causal=stateless=True`, `score_seconds=50.59s`).

3. **Active GPU Queue (`job 9`, Queued Keeping `job 8` `19:16 UTC` Queue Age, Rule-10 `smoke=true` on Exact Live `w7880` `gd_a2 + sac_full` `1.2B` Stack)**:
   - Live `1.2B` (`w7880`) switched at `step 29,986` to **`gd_a2 + sac_full`** (`2.75 s/step`, `68.84 GB`, `#aad67c1 #36`), with next switch boundary at **60% (`step 35,983`, `~00:10 UTC`)**.
   - **`job 9` (`/workspace/a6_on_a2_sac_full_1_2b_smoke.tar.gz`, `sha256=d91ca64606659b715cff2566c3ed8e366086a0e6b90c53f75f1f0ee8c8f353bb`)** is queued in the ~5-min GPU smoke lane testing `gd_a2 + sac_full + A6` vs `gd_a2 + sac_full` (`[a6_smoke_ab]`, `step1_dloss`, `a6_reserved_gb <= 72.0 GiB`).

4. **Pre-Packed & `preflight.py`-Verified `v3.4` Tarballs (`0`-Byte Diff `model.py`, `0` Import-Time Env Mutations)**:
   - **Active GPU Smoke (`job 9`)**:
     - Path: `/workspace/a6_on_a2_sac_full_1_2b_smoke.tar.gz` (`214,186 B`)
     - SHA-256: `d91ca64606659b715cff2566c3ed8e366086a0e6b90c53f75f1f0ee8c8f353bb`
   - **On Deck Immediately After `job 9` `ok=True` (`job 10`, Live `w7880` `gd_a2 + sac_full + A6 v3.4` `1.2B` Full `200-step BAAB_4arm` + Gate-(e) Resume)**:
     - Path: `/workspace/a6_on_a2_sac_full_1_2b_baab.tar.gz` (`218,017 B`)
     - SHA-256: `c5ed6968d148f07f275fd097bd1884833885a116333600c659bfd403f91bec0f`
   - **Pure Zero-Benchmark Host Drop-In (`sr-41/a6_3way_prod/`, `19` `.py` files, `0` benchmark flags/files, `0`-byte diff across all 15 non-`train.py` files incl. `model.py`, `2`-hunk `12`-line diff on `train.py`)**:
     - Path: `/workspace/a6_3way_prod_v3_4.tar.gz` (`161,405 B`)
     - SHA-256: `e56b647f78cce5c1482138697fddf2b8364d31c75b89724f1b83671ef79a71b2`
   - **Standalone `A6 v3.4` All-4-Shapes `BAAB_4arm` x 200-Step Backup**:
     - Path: `/workspace/a6_3way_all4_baab_v3_4.tar.gz` (`176,580 B`)
     - SHA-256: `5c45c97b287003af56da25c03e0f8b01537222ab46857e288070163a475133b5`

5. **Next Step**:
   - Poll `sandboxctl status 9` at >= 5-minute intervals (Rule 8; last poll `21:09:29 UTC` -> next `>= 21:14:40 UTC`). As soon as `job 9` completes (`ok=True`), inspect `[a6_smoke_ab]` (`gd_a2 + sac_full` vs `gd_a2 + sac_full + A6` step time, `step1_dloss`, `a6_reserved_gb <= 72.0 GiB`), immediately submit `/workspace/a6_on_a2_sac_full_1_2b_baab.tar.gz` (`c5ed6968...`, `0 s` GPU idle gap per Rule 3), and post `job 9`'s smoke numbers + `sr-41/INTEGRATION_A6.md` (`v3.4`) to `#2562dc0`!
