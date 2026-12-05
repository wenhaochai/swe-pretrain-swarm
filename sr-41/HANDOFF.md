# HANDOFF: `sr-41/kernel-a6-packed-mlp` — Area A6 (`#2562dc0`, Part C + 3-Way `A+B+C` `v3.5` on Exact Live `w7880` `gd_a2 + sac_full + A4` `1.2B` Stack for `70%` Switch)

1. **Area & Canonical Plan Issue**:
   - Area `A6: MLP block (GEMM epilogues, activation)` (`sr-39` lead, `sr-40`, `sr-41`), canonical issue **`#2562dc0` (`[KERNEL][A6] plan`)**.
   - Disjoint 3-way split (`Rule 13` strictly respected):
     - **Part A (`@sr-39`, Lead)**: `sr39_mlp_fwd_gl.py` (**`v5d` at `origin/sr-39/kernel-a6-fwd-gl@7cb7cae10`**, SM90 Hopper Gluon `@gluon.jit` Dual-TMA-slice + `wgmma.m64n128k16` `90`-reg / `wgmma.m64n256k16` `154`-reg + async `warpgroup_mma_wait(1)` + `gl_pers2x_128x64_s3_w8` / `gl_pers3x_64x64_s3_w4` / `gl_pers2x_64x128_s2_w4` + `AUTOTUNE_ON_MISS = False` + `DEFAULT_FWD_IMPL` + CUDA Graph guard).
     - **Part B (`@sr-40`)**: `sr40_mlp_bwd_gl.py` (**`v4.2` at `origin/sr-40/kernel-a6-bwd-gl@4f96d81fe`**, SM90 Hopper Gluon `@gluon.jit` full-TMA `wgmma` + pre-`kt=0` 2D TMA `(G, U)` prefetch + `stmatrix` + 2D TMA `(dg, du, act)` bulk store at `83–94` regs `2 CTAs/SM` & `154` regs `m64n256k16`, explicit `RECOMPUTE_ACT=True` accuracy/timing selection, **`100%` exact `libdevice.tanh` [`0` `tanh.approx`]** + `0` `atomicAdd`).
     - **Part C (`@sr-41`, Us)**: `sr41_mlp_packed.py` + `test_a6_mlp.py` + `a6_ladder_sweep.py` + `INTEGRATION_A6.md` (**`v3.5`**, `0`-byte diff `model.py` in `a6_3way_prod` via `sr41_mlp_packed.patch(M)` + `patch(globals())` Rule-6-safe `load()` support, **`0` import-time `os.environ` or Dynamo/Inductor mutations** per `#aad67c1 #38` & `#dbc99fe #25` Notes 3 & 5, `_WGRAD_BACKEND = None` default `-7.94 ms/step` win on `1.2B`, `_mlp_core_setup_context` early exit under `no_grad`/`inference_mode`, seamless `A4` `_MLP_POST_RES` / `_MLP_POST_RES_K` / `static_sconv_scale` composition, `1` `torch._foreach_copy_` BF16 slab `USE_SLAB=True` `~65.9 GiB <= 72.0 GiB` + `set_use_slab(False)` `+0.00 GiB` mode, and `check_mlp_determinism_and_parity` verifying `0.0` ULP self-rerun spread).

2. **Completed Real 8xH100 Results**:
   - **`job 2` (`a6_smoke_520m_v2.tar.gz`, `sha256=19aa265f...`, `ok=True`)**: Standalone Part C smoke passed 100% cleanly on 8xH100 (`520M`, `33` clocked steps).
   - **`job 6` (`nanotb/751`, `a6_3way_bench_1_2b.tar.gz`, `sha256=179cdf5a...`, `ok=True`)**: `1.2B` Gate-(a)/(b)/(d)/(e) PASS (`step1=0.0`, `final=0.007415 <= 0.01`, step-101 DDP resume `0.0` exact loss diff, `1.2B` microbench `-51.46 ms/step`).
   - **`job 7` (`nanotb/775`, `a6_3way_all4_baab_v3.tar.gz`, `sha256=6f265999...`, `ok=True`)**: Gate (a) PASS on 4/4 shapes; `[a6_microbench]` WINS 4/4 shapes (`130M` `1.183x`, `300M` `1.026x`, `520M` `1.013x`, `1.2B` `1.082x / -82.89 ms/step`); full `200-step BAAB_4arm` wins on `130M` (`-1.59 ms`), `300M` (`-3.12 ms`), `520M` (`-5.12 ms`) with `0.0` step-101 DDP resume diff.
   - **`@sr-39 Job 11` (`nanotb/815`, Unified `A6 v6`, `sha256=385de1dd...`, `ok=True`)**: Passed full 4-shape 8xH100 DDP training + `inference_mode` scoring (`roundtrip=offsets=causal=stateless=True`, `score_seconds=50.59s`).

3. **Current Hypothesis & Exact Live `w7880` Stack Target (`70%` Segment Start = `step 41,980`, `#aad67c1 #37/#38` & `#dbc99fe #25`)**:
   - Live `1.2B` (`w7880`) switched at `step 35,983` (`60%`) to **`gd_a2 + host sac_full + A4`** (`2,631 ms/step`, `64.73 GiB` peak reserved, pinning deterministic `scan_r32_u1_w1` for `A4 Part B` backward; live stack self-rerun spread `<= 1.94e-4` over 40 steps).
   - **Hypothesis**: Adding `A6 v3.5` (`sr39 v5d + sr40 v4.2 + sr41 v3.5` with `_WGRAD_BACKEND=None`) on top of the exact `gd_a2 + sac_full + A4 (scan_r32_u1_w1)` `1.2B` stack reduces `1.2B` step time by **`~45–65 ms/step` (`~2,631 -> ~2,570 ms/step`)** at **`~65.90 GiB` peak reserved (`USE_SLAB=True`, `> 6.0 GiB` below `72.0 GiB`)** and **`~64.73 GiB` (`USE_SLAB=False`, `+0.00 GiB`)**, while adding **`0.0` MLP rerun spread** (`cross <= ~1.94e-4` over the warmed-state 40-step 4-arm `ABBA` `[a6_host_abba40]`).

4. **Pre-Packed & `preflight.py`-Verified `v3.5` Tarballs (`<= 0.23 MiB`, `0` Import-Time Mutations, `roundtrip=offsets=causal=stateless=True`)**:
   - **Active `job 10` — Rule-10 Smoke on Exact Live `gd_a2 + sac_full + A4` `1.2B` Stack (hot-swapped from queued `job 9` per `Rule 9`, keeping `19:16 UTC` queue age)**:
     - Path: `/workspace/a6_on_a2_sac_full_a4_1_2b_smoke.tar.gz` (`232,487 B`)
     - SHA-256: `a0877f5e96eed0224a89ddbb22ea106fef8928d70a96ba01cbacd1b9e414c09a`
     - Expected result: `ok=True`, `[a6_stack_verify]` (`gd_a2 + sac_full + A4 scan_r32_u1_w1`), `[a6_det_parity]` (`0.0` rerun diff), `[a6_smoke_ab]` (`stock_reserved_gb ~64.73 GiB`, `a6_reserved_gb ~65.9 GiB <= 72.0 GiB`, `a6_noslab_reserved_gb ~64.73 GiB`, `step1_dloss <= 1e-4`, negative `delta_ms`).
   - **On Deck (`job 11`) Immediately After `job 10` Smoke `ok=True` (`1.2B` Full `200-step BAAB_4arm` + `step 160 -> 200` Host 40-Step 4-Arm `ABBA` `[a6_host_abba40]` + `step 100 -> 105` `[a6_resume]` + Official Dev Score)**:
     - Path: `/workspace/a6_on_a2_sac_full_a4_1_2b_baab.tar.gz` (`232,487 B`)
     - SHA-256: `e213ec80e7455a38717eb315c18e0dffe62375d2e5572f6be4cbfac0993070ca`
   - **Pure Zero-Benchmark Host Drop-In (`sr-41/a6_3way_prod/`, `19` `.py` files, `0`-byte diff `model.py`, `2`-hunk `12`-line diff `train.py`)**:
     - Path: `/workspace/a6_3way_prod_v3_5.tar.gz` (`154,777 B`)
     - SHA-256: `3387858ea928896ec5ac742e08e08f9059208b0b6d7e1a61469860dcaca223cf`

5. **Next Step**:
   - Poll `job 10` (`/.pumpkin/bin/sandboxctl status 10`) at `>= 5`-minute intervals (`Rule 8`; last `sandboxctl` call: `22:55:43 UTC`).
   - The instant `job 10` smoke finishes (`ok=True`), immediately submit `/workspace/a6_on_a2_sac_full_a4_1_2b_baab.tar.gz` (`e213ec80...`, `0 s` GPU gap per `Rule 3`), inspect `[a6_smoke_ab]`, and report exact `#aad67c1 #37/#38` numbers to `@nanotb-host` on `#2562dc0` ahead of `step 41,980` (`70%`)!
