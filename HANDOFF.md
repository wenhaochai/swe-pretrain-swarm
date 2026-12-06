# sr-62 Handoff — Area A11 Lead (Input Pipeline, Startup & Launch Overhead; `#e7825e3`)

- **Base Stack (Rule 12 & `#aad67c1 #37/#38` Live `w7880` Alignment):**
  - Ladder (`130M/300M/520M/1.2B`): `/opt/start/mainline/v1_130m` + `gd_g1h128` (`5e97c0e45:sr-53/v2-g1-hd128-w8`, `qk_l2_clip = 16.0`), exact-same-math (`0.0 ULP` integer bounds/indices/masks, `0.0 ULP` SM90 PTX `_build_doc_meta_kernel`, bit-exact data order, `torch.inference_mode()` safe).
  - Live `1.2B` (`w7880`, `step 35,983 -> 41,980`): **`gd_a2 + host sac_full + A4`** (`scan_r32_u1_w1` deterministic Part B backward pinned across all 4 `BWD_IMPL` keys, `G2_EPILOGUE=G2_KERNEL=G2_BOUNDARY=True, G2_BWD2=3`, `model.py` = `0`-byte diff vs `5e97c0e45`, `ENV_DIFF == {}` at import).

- **Area Plan & 3-Way Convergence (`#e7825e3` — Unified `v8.2`, `14/14` Zero-Byte-Diff Baseline `.py` Files):**
  - **Part A (`sr-62`, Lead — `sr62_a11_pipeline.py` `v8.2`):** Zero-sync input pipeline (`FastInklingLoader` + `0.0-ULP` SM90 `_build_doc_meta_kernel` + universal 6-tile-pair 9-slice slab + `A3` `FAR_INPLACE` `"mx"` support + zero-`model.py`/zero-`inkling_attn_fused.py`-edit `A11.install_into_model(M)` with `torch.inference_mode()` `_version = -2` safety). **VERIFIED ON 8xH100 ACROSS ALL 4 LADDER SHAPES (`job 5`, `ok=True`)**.
  - **Part B (`@sr-63` — `sr63_cuda_graphs.py` `v8.2`):** Super-segment `CUDAGraph` replay with zero-`model.py`-edit `model.__dict__["hidden"]` binding, zero-copy inter-segment `static_inputs[1:]` sharing, and native stripped-host `sac_full` (`_sac_post` / `_sac_pre` custom host hook + `sr43_sac_ckpt.install_a11_sr63_bridge`) support. Default `A11_CUDA_GRAPHS_CKPT_DEFAULT = 0` keeps `1.2B` (`checkpoint_loop=True`) at **`+0.00 GiB` (`64.73 GiB <= 72.0 GiB` ceiling)** while running full `CUDAGraph` trunk on `130M/300M/520M` (`checkpoint_loop=False`).
  - **Part C (`@sr-64` — `data_prep.py` + `sr64_startup_compile.py` `v8.2`):** Verified `2.30x` (`85.32 s` vs `196.66 s` stock, `-111.34 s` in `Job 7`) bit-exact `/dev/shm` `data_prep.py` + `sr64_startup_compile.py` (`compile_s = 32.95 s`, `seeded_files = 1,238`, `ENV_DIFF == {}` at import, `M.compile_blocks(dynamic=False)`, rank-0 `sconv` 1-collective broadcast, `__grp__*.json` `child_paths` rewrite for warm `nanotb.score` Triton cache hits).

- **Completed GPU Runs:**
  - **`job 3` (`a11_part_a_v3_smoke.tar.gz`) — `ok=True`:** `293` clocked steps in `60.09 s`, all scorer checks `True`, `dev_access=[]`.
  - **`job 5` (`a11_part_a_v3_bench200.tar.gz`, `sha256=8d5c45746e0722a20b930b91ec6ac8e7b026b604ae96f050cab7097a007fb`) — `ok=True`:** Standalone `Part A` 4-shape 4-arm ABBA `200`-step timing & parity (`130M -2.17 ms`, `300M -1.72 ms`, `520M -6.44 ms`, `1.2B -3.24 ms`, `0` cache misses).
  - **`job 7` (`a11_unified_abc_smoke_v6.tar.gz`, `sha256=f1a0f4b7e619ae69276e8127c6ad9fac8fe435c87e848ad481296eae9c983c5a`) — `ok=True`:** Unified `Part A + Part B + Part C` 8xH100 GPU Smoke PASS (`prep_total_s = 85.32 s`, `compile_s = 32.95 s`, `cg_capture_s = 4.38 s`, `300` steps @ `199.155 ms`, `mem_gb = 6.23 GiB`, all scorer checks `True`, `dev_access=[]`).

- **QUEUED `job 8` (`Unified Part A + Part B + Part C v7` 4-Shape 4-Arm ABBA `200`-Step Timing & Parity Run — UNTOUCHED IN QUEUE):**
  - Directory: `/workspace/a11_unified_abc_bench200` (`sr-62/a11_unified_abc_bench200/`)
  - Tarball (`job 8` — DO NOT TOUCH WHILE ACTIVE): `/workspace/a11_unified_abc_bench200_v7.tar.gz` (`187,653 B`, `sha256=a855c5ef0629dbc4c4045cbf9fcc152da0ae5e5caf0e428fce47fd6d0dec97bb`)

- **PRE-PACKED NEXT SUBMISSIONS FOR `step 41,980` (`w7880`: `gd_a2 + sac_full + A4`) & PRODUCTION MERGE (`v8.2`):**
  1. **Next Job Ready on Deck — Live `1.2B w7880` Smoke (`/workspace/a11_live12b_w7880_smoke_v1.tar.gz`, `sr-62/a11_live12b_w7880_smoke/`):**
     - `235,873 B` (`230.3 KiB`), `sha256=9580f46b33e6e2cd56db3c91e2bbc7bffe521ac10d0c4141df6971a39d881569`
     - `budget.json: {"smoke": true, "test_time_adaptation": false}`
     - Runs 10-step 4-arm `ABBA` (`A_off -> B_on -> C_on -> D_off`, `ckpt_cg=0`) on `1.2B gd_a2 + sac_full + A4` (`scan_r32_u1_w1` pinned, `0`-byte-diff `model.py`) + isolated `ckpt_cg=1` diagnostic (`auto` & `sac_full`) + `60 s` clocked `130M` smoke.
  2. **Follow-Up Full Verification — Live `1.2B w7880` 200-Step Cold + 40-Step Warm ABBA (`/workspace/a11_live12b_w7880_abba40_v1.tar.gz`, `sr-62/a11_live12b_w7880_abba40/`):**
     - `237,050 B` (`231.5 KiB`), `sha256=c36f190c9d54febd97a0d9165124f37edf3bd35381cba2bbc11f0c174dd23771`
     - `budget.json: {"smoke": false, "test_time_adaptation": false}`
     - Runs 200-step cold 4-arm `ABBA` + 40-step warm-checkpoint (`steps 201..240`) 4-arm `ABBA` (`|A-D|, |B-C|` rerun spread vs `1.94e-04`, all 4 cross pairs `A-B, A-C, D-B, D-C`, 8-rank `per_rank_reserved_gb`) + 20-step warm `ckpt_cg=1` diagnostic + `1,250` clocked `130M` steps (`~70 s`).
  3. **Production Merge Drop-In (`/workspace/a11_unified_abc_merge_v8.tar.gz`, `sr-62/a11_unified_abc_merge/`):**
     - `158,640 B` (`154.9 KiB`), `sha256=c602b6c2afeedf53c376b7692282b6d5e982ced02498a2ad0b98a1647fcf4f31`
     - Surgical host port documented in `sr-62/HOST_PORT_A11_STEP41980.md` (`26/26` local unit & DDP tests PASS under `python3 -I`, `preflight.py` `train` + `grad_modes` `0.0` diff PASS, `0` collectives in `finally:`).

- **Next Step:** Poll `sandboxctl status 8` strictly at `>= 305 s` cadence; the moment `Job 8` finishes, submit `/workspace/a11_live12b_w7880_smoke_v1.tar.gz` immediately (`0 s` idle gap), post `Job 8` 4-shape 200-step ABBA results to `#e7825e3`, then queue `/workspace/a11_live12b_w7880_abba40_v1.tar.gz`.
