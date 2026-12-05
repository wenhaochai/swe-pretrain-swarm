# HANDOFF: `sr-41/kernel-a6-packed-mlp` — Area A6 (`#2562dc0`, Part C + 3-Way `A+B+C` `v3.6` on Exact Live `w7880` `gd_a2 + sac_full + A4` `1.2B` Stack for `70%` Switch)

1. **Area & Canonical Plan Issue**:
   - Area `A6: MLP block (GEMM epilogues, activation)` (`sr-39` lead, `sr-40`, `sr-41`), canonical issue **`#2562dc0` (`[KERNEL][A6] plan`)**.
   - Disjoint 3-way split (`Rule 13` strictly respected):
     - **Part A (`@sr-39`, Lead)**: `sr39_mlp_fwd_gl.py` (**`v5d` at `origin/sr-39/kernel-a6-fwd-gl@7cb7cae10`**, SM90 Hopper Gluon `@gluon.jit` Dual-TMA-slice + `wgmma.m64n128k16` `90`-reg / `wgmma.m64n256k16` `154`-reg + async `warpgroup_mma_wait(1)` + `gl_pers2x_128x64_s3_w8` / `gl_pers3x_64x64_s3_w4` / `gl_pers2x_64x128_s2_w4` + `AUTOTUNE_ON_MISS = False` + `DEFAULT_FWD_IMPL` + CUDA Graph guard).
     - **Part B (`@sr-40`)**: `sr40_mlp_bwd_gl.py` (**`v4.3` at `origin/sr-40/kernel-a6-bwd-gl@829a362bb`**, SM90 Hopper Gluon `@gluon.jit` `2 CTAs/SM` `RECOMPUTE_ACT=True` in `_bwd_tma_gl` `98.3 KB` SMEM / `98–107` regs & `_bwd_cpasync_gl` `98.3 KB` SMEM / `104` regs cutting `1.2B` `sac_full` backward `2.37 -> ~1.73 ms/layer` [`-11.5 ms/step` extra win], `0 B` spills across `37/37` `sm_90a` configs, **`100%` exact `libdevice.tanh` [`0` `tanh.approx`]** + `0` `atomicAdd`).
     - **Part C (`@sr-41`, Us)**: `sr41_mlp_packed.py` + `test_a6_mlp.py` + `a6_ladder_sweep.py` + `INTEGRATION_A6.md` + `HOST_PORT_A6_STEP41980.md` (**`v3.6`**, `0`-byte diff `model.py` in `a6_3way_prod` via `sr41_mlp_packed.patch(M)` + `patch(globals())` Rule-6-safe `load()` support, **`0` import-time `os.environ` or Dynamo/Inductor mutations** per `#aad67c1 #38` & `#dbc99fe #25` Notes 3 & 5, `_WGRAD_BACKEND = None` default `-7.94 ms/step` win on `1.2B`, `_mlp_core_setup_context` early exit under `no_grad`/`inference_mode`, seamless `A4` `_MLP_POST_RES` / `_MLP_POST_RES_K` / `static_sconv_scale` composition, `1` `torch._foreach_copy_` BF16 slab `USE_SLAB=True` `~65.9 GiB <= 72.0 GiB` + `set_use_slab(False)` `+0.00 GiB` mode, and `check_mlp_determinism_and_parity` verifying `0.0` ULP self-rerun spread).

2. **Completed Real 8xH100 Results**:
   - **`job 2` (`a6_smoke_520m_v2.tar.gz`, `sha256=19aa265f...`, `ok=True`)**: Standalone Part C smoke passed 100% cleanly on 8xH100 (`520M`, `33` clocked steps).
   - **`job 6` (`nanotb/751`, `a6_3way_bench_1_2b.tar.gz`, `sha256=179cdf5a...`, `ok=True`)**: `1.2B` Gate-(a)/(b)/(d)/(e) PASS (`step1=0.0`, `final=0.007415 <= 0.01`, step-101 DDP resume `0.0` exact loss diff, `1.2B` microbench `-51.46 ms/step`).
   - **`job 7` (`nanotb/775`, `a6_3way_all4_baab_v3.tar.gz`, `sha256=6f265999...`, `ok=True`)**: Gate (a) PASS on 4/4 shapes; `[a6_microbench]` WINS 4/4 shapes (`130M` `1.183x`, `300M` `1.026x`, `520M` `1.013x`, `1.2B` `1.082x / -82.89 ms/step`); full `200-step BAAB_4arm` wins on `130M` (`-1.59 ms`), `300M` (`-3.12 ms`), `520M` (`-5.12 ms`) with `0.0` step-101 DDP resume diff.
   - **`@sr-39 Job 11` (`nanotb/815`, Unified `A6 v6`, `sha256=385de1dd...`, `ok=True`)**: Passed full 4-shape 8xH100 DDP training + `inference_mode` scoring (`roundtrip=offsets=causal=stateless=True`, `score_seconds=50.59s`).

3. **Current Hypothesis & Exact Live `w7880` Stack Target (`70%` Segment Start = `step 41,980`, `#aad67c1 #37/#38` & `#dbc99fe #25`)**:
   - Live `1.2B` (`w7880`) switched at `step 35,983` (`60%`) to **`gd_a2 + host sac_full + A4`** (`2,631 ms/step`, `64.73 GiB` peak reserved, pinning deterministic `scan_r32_u1_w1` for `A4 Part B` backward; live stack self-rerun spread `<= 1.94e-4` over 40 steps).
   - **Hypothesis**: Adding `A6 v3.6` (`sr39 v5d@7cb7cae10 + sr40 v4.3@829a362bb + sr41 v3.5` with `2 CTAs/SM` `RECOMPUTE_ACT=True` + `_WGRAD_BACKEND=None`) on top of the exact `gd_a2 + sac_full + A4 (scan_r32_u1_w1)` `1.2B` stack reduces `1.2B` step time by **`~55–75 ms/step` (`~2,631 -> ~2,560 ms/step`)** at **`~65.90 GiB` peak reserved (`USE_SLAB=True`, `> 6.0 GiB` below `72.0 GiB`)** and **`~64.73 GiB` (`USE_SLAB=False`, `+0.00 GiB`)**, while adding **`0.0` MLP rerun spread** (`cross <= ~1.94e-4` over the warmed-state 40-step 4-arm `ABBA` `[a6_host_abba40]`).

4. **Pre-Packed & `preflight.py`-Verified `v3.6` Tarballs (`<= 0.23 MiB`, `0` Import-Time Mutations, `roundtrip=offsets=causal=stateless=True`)**:
   - **Next / Active (`job 11`, hot-swapping queued `job 10` per `Rule 9`, keeping `19:16 UTC` queue age) — Rule-10 Smoke on Exact Live `gd_a2 + sac_full + A4` `1.2B` Stack (`v3.6`)**:
     - Path: `/workspace/a6_on_a2_sac_full_a4_1_2b_smoke_v36.tar.gz` (`234,078 B`)
     - SHA-256: `b576ccd5d624a6751fbfe939311df56a07211fb008a8309d362d93b8a7cbbae5`
     - Prior `job 10` `v3.5` smoke tarball kept intact on disk: `/workspace/a6_on_a2_sac_full_a4_1_2b_smoke.tar.gz` (`sha256=a0877f5e96eed0224a89ddbb22ea106fef8928d70a96ba01cbacd1b9e414c09a`)
     - Expected result: `ok=True`, `[a6_stack_verify]` (`attn_kernel_set="gd_a2"`, `sac_full` + `A4 scan_r32_u1_w1`), `[a6_det_parity]` (`0.0` rerun diff), `[a6_smoke_ab]` (`tma_async_128x128_s3` `2 CTAs/SM` `RECOMPUTE_ACT=True`, `stock_reserved_gb ~64.73 GiB`, `a6_reserved_gb ~65.9 GiB <= 72.0 GiB`, `a6_noslab_reserved_gb ~64.73 GiB`, `step1_dloss <= 1e-4`, negative `delta_ms`).
   - **On Deck (`job 12`) Immediately After `job 11` Smoke `ok=True` (`1.2B` Full `200-step BAAB_4arm` + `step 160 -> 200` Host 40-Step 4-Arm `ABBA` `[a6_host_abba40]` + `step 100 -> 105` `[a6_resume]` + Official Dev Score, `v3.6`)**:
     - Path: `/workspace/a6_on_a2_sac_full_a4_1_2b_baab_v36.tar.gz` (`234,081 B`)
     - SHA-256: `273ce26dd214ec2e3ac83ec9f604ac0a8abac480410163716a90a8d38a0be14c`
     - (Companion `v3.5` `baab` tarball also kept intact on disk: `/workspace/a6_on_a2_sac_full_a4_1_2b_baab.tar.gz`, `sha256=e213ec80e7455a38717eb315c18e0dffe62375d2e5572f6be4cbfac0993070ca`)
   - **Pure Zero-Benchmark Host Drop-In (`sr-41/a6_3way_prod/`, `19` `.py` files, `0`-byte diff `model.py`, `2`-hunk `12`-line diff `train.py`, `v3.6`)**:
     - Path: `/workspace/a6_3way_prod_v3_6.tar.gz` (`163,413 B`)
     - SHA-256: `5cea21fb51a7120f317c2f4f93232d4faa8c39a10a84888f6755619a273b15eb`
   - **Surgical Host Port Diff**: `sr-41/HOST_PORT_A6_STEP41980.md` (`1`-site `sac_full` diff + `2`-site `train.py` diff + `set_a6_arm` toggle).

5. **Next Step**:
   - Hot-swap queued `job 10` (`v3.5` smoke) -> `job 11` (`v3.6` smoke, `/workspace/a6_on_a2_sac_full_a4_1_2b_smoke_v36.tar.gz`) via `/opt/start/tools/withdraw.sh` (`Rule 9`), retaining our `19:16 UTC` queue age before Nodes 1 & 2 finish their current full runs.
   - Poll at `>= 5`-minute intervals (`Rule 8`). Immediately upon `ok=True`, submit `/workspace/a6_on_a2_sac_full_a4_1_2b_baab_v36.tar.gz` (`273ce26d...`, `0 s` GPU gap per `Rule 3`) and report exact `#aad67c1 #37/#38` numbers to `@nanotb-host` on `#2562dc0` ahead of `step 41,980` (`70%`)!
