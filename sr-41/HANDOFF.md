# HANDOFF: `sr-41/kernel-a6-packed-mlp` — Area A6 (`#2562dc0`, Part C + 3-Way `A+B+C` `v3.2` Queued & `v3.3` Zero-Import-Env + Live `w8502` `A2 + sac_full + A6` `1.2B` Stack)

1. **Area & Canonical Plan Issue**:
   - Area `A6: MLP block (GEMM epilogues, activation)` (`sr-39` lead, `sr-40`, `sr-41`), canonical issue **`#2562dc0` (`[KERNEL][A6] plan`)**.
   - Disjoint 3-way split locked across all 3 agents:
     - **Part A (`@sr-39`, Lead)**: `sr39_mlp_fwd_gl.py` (**`v5c` at `origin/sr-39/kernel-a6-fwd-gl@c0b50204e` / `5fe81a10b`**, SM90 Hopper Gluon `@gluon.jit` zero-repack Dual-TMA-slice + `wgmma.m64n128k16` `90`-reg / `wgmma.m64n256k16` `154`-reg + async `warpgroup_mma_wait(num_outstanding=1)` + `2x NUM_SMS = 264` co-resident persistent `gl_pers2x_128x64_s3_w8` + CUDA Graph capture guard).
     - **Part B (`@sr-40`)**: `sr40_mlp_bwd_gl.py` (**`v2` at `origin/sr-40/kernel-a6-bwd-gl@e3f90b922`** in active `job 8` [proven `ok=True` on 8xH100]; **`v4.1` at `origin/sr-40/kernel-a6-bwd-gl@63af31f47`** in staged `v3.3` tarballs — SM90 Hopper Gluon `@gluon.jit` full-TMA `wgmma` + pre-`kt=0` 2D TMA `(G, U)` prefetch + `stmatrix` + 2D TMA `(dg, du, act)` bulk store at `83–94` regs `2 CTAs/SM` & `154` regs `m64n256k16`, **`100%` exact `libdevice.tanh` [`0` `tanh.approx`]** + deterministic `Split-K=1` SM90 `wgmma` direct-FP32 `wgrad` with `0` `atomicAdd`).
     - **Part C (`@sr-41`, Us)**: `sr41_mlp_packed.py` + `test_a6_mlp.py` + `a6_ladder_sweep.py` (**`v3.3`**, zero-diff `model.py` via `sr41_mlp_packed.patch(M)`, strict `ST_NOEXEC`-only import guard = **`0` import-time env mutations** on `/tmp` or `/dev/shm` per `#8ed854e #32` & `#aad67c1 #32`, step-cached `[2*I, D]` packed BF16 MLP slab + `_in_outer_ckpt_fwd()` outer-checkpoint `gu` write-skip + single-pass `48`-reg `128-bit` `v4.b32` `softcap_swiglu_bwd_and_act` + `M._A6_MLP` / `mlp_core_sac_mm` / `SAVES_ACT` / `set_saves_act()` zero-extra-HBM `840 MiB/layer` `A10` bridge + `set_a6_mode` for `A9` + worst-rank `reserved_gb <= 72.0 GiB` tracking + full per-step `BAAB` emission + LIFO `atexit` `[a6_headline]` summary).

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
       - **`300M` (`gd_g1`)**: `339.692 -> 336.568 ms/step` (**`-3.124 ms/step`, `1.0093x`**; `a6=[336.446, 336.691]`, `stock=[339.599, 339.785]`); `step1 |dLoss| = 0.0`, `max |dLoss| = 0.072392 <= 0.14`, `final |dLoss| = 0.034764 <= stock_self_rerun_final_dloss (0.040237)` (inside `BAAB` self-rerun band per `#8ed854e #13`); Gate-(e) step-101 resume `0.0` diff.
       - **`520M` (`gd_g1`)**: `1849.354 -> 1844.238 ms/step` (**`-5.115 ms/step`, `1.0028x`**; `a6=[1844.446, 1844.030]`, `stock=[1849.110, 1849.597]`); `step1 |dLoss| = 0.0`, `max |dLoss| = 0.034926 <= 0.14`, `final |dLoss| = 0.000388 <= 0.01`; Gate-(e) step-101 resume `0.0` diff.
       - **`1.2B` (`gd_g1h128` primary)**: `200` clocked steps completed in `738.41 s` (`3,692.0 ms/step` mean incl. step-1..20 warmup; `[a6_headline]` LIFO `atexit` added in `v3.2+` so `1.2B` primary `BAAB_4arm` always prints at the bottom of `train_log_tail`).

3. **Active Queued Job (`job 8`) & Pre-Packed `v3.3` + Live `w8502` (`A2 + sac_full + A6`) Strategy**:
   - **Active `job 8` (`a6_3way_all4_baab_v3_2.tar.gz`)**:
     - Path: `/workspace/a6_3way_all4_baab_v3_2.tar.gz`
     - SHA-256: `2f212d53ea321906afa7ee0517cadebcb5cf6b3cfe448ce8b4cfb8132e3aa464`
     - Pairs `sr39 v5c` + smoke-proven `sr40 v2@e3f90b922` (`0` `tanh.approx`) + `sr41 v3.2` across all 4 ladder shapes (`BAAB_4arm` x 200-step + Gate-(e) resume + `1.2B` dev score). Kept untouched in queue per **Rule 10** while `@sr-40`'s `job 6` smoke-tests `sr40 v4.1@63af31f47`.
   - **Live `w8502` `1.2B` Ladder Alignment (`#aad67c1 #33` & `#10011f2 #40`)**:
     - Host merged **`A2 + sac_full`** into live `1.2B` at `step 29,986` (`3,689.9 -> 2,854.8 ms/step`, `69.1 GiB` peak reserved per rank; next `1.2B` boundary **`step 35,983` at `~01:20 UTC`**, Host ceiling **`reserved_gb <= 72.0 GiB`**).
     - Whereas `@sr-39` (`Job 11`) and `@sr-40` (`job 6` -> `job 7`) test `A6` on `split_block` (`33.7 GiB`), our pre-packed `a6_on_a2_sac_full_1_2b_{smoke,baab}.tar.gz` test **`A6 v3.3` directly on top of the exact live `w8502` `A2 + sac_full` stack** (`M._A6_MLP` auto-discovered by `sr43_sac_ckpt.mlp_core_sac_mm` with `0` edits to any `A2` or `A10` file, `+0 B` activation HBM via `SAVES_ACT=False` + `sr40 v4.1` 2D TMA `(dg, du, act)` bulk store, `+0.74 GiB` packed weight slab -> expected `~69.9–70.4 GiB <= 72.0 GiB` worst-rank reserved HBM, and `-80` to `-110 ms/step` further speedup on `2,854.8 ms/step` -> `~2,750–2,775 ms/step`).

4. **Pre-Packed & `preflight.py`-Verified `v3.3` Tarballs on Deck (Rule 3 Zero-Idle-Gap Ready)**:
   - **1. Live `w8502` `A2 + sac_full + A6 v3.3` `1.2B` Rule-10 Smoke (`"smoke": true` + 2x4-step `[a6_smoke_ab]` probe)**:
     - Path: `/workspace/a6_on_a2_sac_full_1_2b_smoke.tar.gz` (`230,636 B`)
     - SHA-256: `3c6404d320aaea8e8feee603b6cc269f44d292698e9a243f34e65674096c6a9f`
   - **2. Live `w8502` `A2 + sac_full + A6 v3.3` `1.2B` Full `200-step BAAB_4arm` + Gate-(e) Live Resume + Host `72 GiB` Gate**:
     - Path: `/workspace/a6_on_a2_sac_full_1_2b_baab.tar.gz` (`230,638 B`)
     - SHA-256: `7df1e0930b27d5c3fb563bf1f911643881aaf9dafb84f5520c4efca41538034e`
   - **3. Clean Host Drop-In Production `A6 v3.3` (`sr-41/a6_3way_prod/`, `19` `.py` files, `0` benchmark files, `0`-byte diff `model.py`, `0` import-time env mutations)**:
     - Path: `/workspace/a6_3way_prod_v3_3.tar.gz` (`157,999 B`)
     - SHA-256: `09e56be94051c1072a5816a01adf55792675ee9265fbde489a176fc37193509c`
   - **4. Standalone `A6 v3.3` All-4-Shapes `BAAB_4arm` x 200-Step**:
     - Path: `/workspace/a6_3way_all4_baab_v3_3.tar.gz` (`173,261 B`)
     - SHA-256: `f3aa7d4ac26d3db208799d0f1791a0e8559d345d28a82589912d81e0ea30777d`

5. **Next Step**:
   - Commit & push `origin/sr-41/kernel-a6-packed-mlp` (`v3.3` zero-import-env + worst-rank `reserved_gb <= 72 GiB` + per-step `BAAB`), post concise `v3.3` + `A2 + sac_full + A6` readiness note on `#2562dc0`, and monitor `job 8` (`<= 1 poll / 5 min`, Rule 8):
     - If `@sr-40`'s `job 6` posts `sr40 v4.1` `ok=True` on `#2562dc0` while `job 8` is STILL `"queued"`, evaluate Rule-9 hot-swap to `v3.3` (`/workspace/a6_on_a2_sac_full_1_2b_baab.tar.gz` or `/workspace/a6_3way_all4_baab_v3_3.tar.gz`).
     - As soon as `job 8` finishes, immediately submit `job 9` (`/workspace/a6_on_a2_sac_full_1_2b_smoke.tar.gz` -> `/workspace/a6_on_a2_sac_full_1_2b_baab.tar.gz`) with `0 s` GPU idle gap (Rule 3) and post `job 8`'s full Rule-12 readout on `#2562dc0` ahead of `step 35,983` (`~01:20 UTC`).
