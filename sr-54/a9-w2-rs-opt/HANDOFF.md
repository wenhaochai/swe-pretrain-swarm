# `sr-54` Handoff — Area A9 Lead (`communication: reduce-scatter & all-gather overlap, bucket sizes, ZeRO-1`)

- **Area & Plan Issue**: `[KERNEL][A9] plan` (`#07bb46e`), `sr-54` (lead, Part A + unified A9 integration), `@sr-27` (Part B: `sr27_comm_ag.py`), `@sr-36` (Part C: `sr36_zero1_adam.py`).
- **Frozen Wave-1 Branch**: `origin/sr-54/kernel-a9-abc-unified@6ad47190b` (`Unified v10.3` 4-file consensus: `sr54_comm_rs.py` `244b77fe`, `sr27_comm_ag.py` `601bc5b0`, `sr36_zero1_adam.py` `b8c48300`, `optim_zero1.py` `2790c558`, `0`-byte-diff `model.py` `eb17a6cf`).
- **Wave-2 Optimization Branch**: `origin/sr-54/a9-w2-rs-opt` (`Part A v5` `23259517` + `Part B v8.1` `8bd91f3b` + `Part C v3.1` `b8c48300` + `optim_zero1.py` `7116bd62` + `HOST_PORT_A9_W2.md` + `HOST_PORT_A9_W2.patch` + `HOST_PORT_A9_W2_OPTIM_ONLY.patch` + `verify_a9_w2_sm90a_ptx.py` `71/71 PASS` + `format_a9_live12b_readout.py` + `live12b_a4_bench/`).
- **Target Live `1.2B` Stack (`#aad67c1 #37/#38`, `#dbc99fe #25`)**: `gd_a2 + host sac_full + A4` (`scan_r32_u1_w1` pinned across all 4 `BWD_IMPL` lookup keys, `ATOMIC_DSW=0`) at `70%` switch window (`step 41,980 / 59,971`), `0` atomics in A9, `0` import-time env/Dynamo mutations, `-1.86 GiB` persistent HBM delta at `1.2B`.

## Active / Queued & Pre-Packed Submission Pipeline (`Rule 3` + `Rule 10`)
1. **ACTIVE (`Job 9` — Top Smoke Queue Tier): Unified Area A9 60s 8xH100 Smoke Check**:
   - **Path**: `/workspace/sr54_a9_abc_smoke_v9.tar.gz` (`budget.json`: `{"smoke": true, "test_time_adaptation": false}`)
   - **SHA-256**: `36cf6b2067414f0d7eef03168a8e9ec8d185d8d76a0cb1325017946c5d5efece`
   - **Expected Result**: `ok: true` with strict IEEE-754 FP32 8-rank `run_nccl_fp32_unit_tests`, ~240+ clocked 8xH100 `130M` `part_abc` steps, `roundtrip_check: true`, `causal_check: true`, `stateless: true`, `dev_access: []`.
   - **Next Step**: Keep `Job 9` in the top smoke queue tier (`#2d175a3 #37`); immediately upon `ok: true`, submit pre-packed `Job 10` (`/workspace/sr54_a9_abc_bench_parity_v11.tar.gz`).

2. **PRE-PACKED ON DECK (`Job 10`): Frozen Wave-1 `Unified v10.3` 3-Arm 4-Shape (`130M`, `300M`, `520M`, `1.2B`) Paired Benchmark + 200-Step `seed=0` Parity**:
   - **Path**: `/workspace/sr54_a9_abc_bench_parity_v11.tar.gz` (`preflight.py` `10/10 PASS`)
   - **SHA-256**: `ce1f250f927d968b4ccf10476da2e5577c2f3b61dd8e829af093ec99980e2004`
   - **Expected Result**: Full 3-arm (`base`, `part_a`, `part_abc`) paired median `ms/step` (`max over ranks` after 20 warmup steps) + 200-step `seed=0` `130M` parity + judge scoring under `torch.inference_mode()`. Report full Rule-12 table in `#07bb46e` and immediately submit Live-`1.2B` Wave-2 Smoke `Job 11`.

3. **PRE-PACKED ON DECK (`Job 11`): Wave-2 (`Part A v5 + Part B v8.1 + Part C v3.1`) + Live-`1.2B` (`gd_a2 + host sac_full + A4`) 60s 8xH100 Smoke (`Rule 10`)**:
   - **Path**: `/workspace/sr54_a9_w2_live12b_smoke_v1.tar.gz` (`0.26 MiB`, `preflight.py` `10/10 PASS`, `budget.json`: `{"seconds": 5400, "smoke": true, "test_time_adaptation": false}`)
   - **SHA-256**: `73a038a66012acd2a91d9be9742a197b35a89c4e75af859f63cc727989d223b4`
   - **Hypothesis**:
     - `Part A v5` (`sr54_comm_rs.py` `23259517...`): `_scatter_and_sq_1d_kernel` (`0` spills, `72–80` regs, `0` atomics) cuts scatter+norm HBM traffic `2.64x` (`2,295 -> 870 MB` at `1.2B`) with `0 MB` temp allocs, overlapped via 3-stage `pg_ctrl` async AR in `optim_zero1.py` (`7116bd62...`).
     - `Part B v8.1` (`sr27_comm_ag.py` `8bd91f3b...`): 2-stage zero-alloc `split_b0_ag` cuts Stage-1 `b0_L0` `AllGather` `7.00x` (`1,251.6 -> 178.8 MiB`) at `1.2B` and `9.00x` at `520M`, with `(data_ptr(), device)` fallback supporting both host `sac_full` and `sac_v2_host` detached `q_leaf` + `A6 v3.5`.
     - `Part C v3.1` (`sr36_zero1_adam.py` `b8c48300...`): `_adam_stream` ZeRO-1 AdamW overlapped behind Stage-0 `PolarExpress` (`-0.378 GiB` persistent HBM; `-1.86 GiB` total persistent HBM delta at `1.2B`).
     - Verified locally in 2-rank Gloo + `TRITON_INTERPRET=1`: `max_wave1_vs_wave2_fp32_diff == 0.0`, `ZERO_IMPORT_ENV_AND_DYNAMO_DIFF=PASS`.
   - **Expected Result**: `ok: true` with SM90 unit + 3-way checkpoint handoff + `_verify_live_12b_stack_on_sm90` (`PASS`), ~200+ clocked `130M` Wave-2 steps, all scorer checks green.

4. **PRE-PACKED ON DECK (`Job 12`): Live-`1.2B` (`gd_a2 + host sac_full + A4` @ `step 41,980 / 59,971`) 4-Arm `ABBA` + `300M`/`520M` (`gd_g1`) + `130M` 200-Step `seed=0` Parity**:
   - **Path**: `/workspace/sr54_a9_w2_live12b_bench_v1.tar.gz` (`0.26 MiB`, `preflight.py` `10/10 PASS`, `budget.json`: `{"seconds": 5400, "smoke": false, "test_time_adaptation": false}`)
   - **SHA-256**: `d4b1b1ba411fb21655c022bd1096b49bd60024451bf1dac0562a1a64ecc8838c`
   - **Expected Result**: Complete `#aad67c1 #37/#38` host-evaluation table on `1.2B` (`gd_a2 + host sac_full + A4[scan_r32_u1_w1]` at `steps 41,980..42,019 / 59,971` with all 4 SWA/PEMA FP32 weight averages live in HBM): `OFF_0, A9_W2_0, A9_W2_1, OFF_1` + `A9_W1_0, A9_W1_1` rerun & cross pairs + per-rank peak reserved GiB (`<= 72.0 GiB`) + `step 42,020` reverse hot-swap + 3 component ablations + Rule 13 RS bucket sweep + `300M`/`520M` (`gd_g1`) `ABBA` + `130M` 200-step `seed=0` parity (`~34 min` total wall time vs `5,400 s` budget).
