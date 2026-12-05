# `sr-54` Handoff — Area A9 Lead (`communication: reduce-scatter & all-gather overlap, bucket sizes, ZeRO-1`)

- **Area & Plan Issue**: `[KERNEL][A9] plan` (`#07bb46e`), `sr-54` (lead, Part A + unified A9 integration), `@sr-27` (Part B: `sr27_comm_ag.py`), `@sr-36` (Part C: `sr36_zero1_adam.py`).
- **Frozen Wave-1 Branch**: `origin/sr-54/kernel-a9-abc-unified@6ad47190b` (`Unified v10.3` 4-file consensus: `sr54_comm_rs.py` `244b77fe`, `sr27_comm_ag.py` `601bc5b0`, `sr36_zero1_adam.py` `b8c48300`, `optim_zero1.py` `2790c558`, `0`-byte-diff `model.py` `eb17a6cf`).
- **Wave-2 Optimization Branch**: `origin/sr-54/a9-w2-rs-opt` (`Part A v5 + Part B v7.4 + Part C v3.1` + 3-stage `pg_ctrl` async AR overlap + automatic `LEX._DIRECT_EMBED_STATE` guard).
- **Base**: `/opt/start/mainline/v1_130m` (`gd_joint_opt`) + `G1` (`hd=64`) + `gd_g1h128` (`hd=128`).

## Active / Queued & Pre-Packed Submission Pipeline (`Rule 3` + `Rule 10`)
1. **ACTIVE (`Job 9`): Unified Area A9 `v10.2` (`Part A v4 + Part B v7.3 + Part C v3.1`) 60s 8xH100 Smoke Check**:
   - **Path**: `/workspace/sr54_a9_abc_smoke_v9.tar.gz` (`budget.json`: `{"smoke": true, "test_time_adaptation": false}`)
   - **SHA-256**: `36cf6b2067414f0d7eef03168a8e9ec8d185d8d76a0cb1325017946c5d5efece`
   - **Expected Result**: `ok: true` with strict IEEE-754 FP32 8-rank `run_nccl_fp32_unit_tests`, ~240+ clocked 8xH100 `130M` `part_abc` steps, `roundtrip_check: true`, `causal_check: true`, `stateless: true`, `dev_access: []`.
   - **Next Step**: Immediately upon `Job 9` returning `ok: true`, submit pre-packed `Job 10` (`/workspace/sr54_a9_abc_bench_parity_v11.tar.gz`).

2. **PRE-PACKED ON DECK (`Job 10`): Frozen Wave-1 `Unified v10.3` 3-Arm 4-Shape (`130M`, `300M`, `520M`, `1.2B`) Paired Benchmark + 200-Step `seed=0` Parity**:
   - **Path**: `/workspace/sr54_a9_abc_bench_parity_v11.tar.gz` (`budget.json`: `{"test_time_adaptation": false}`)
   - **SHA-256**: `ce1f250f927d968b4ccf10476da2e5577c2f3b61dd8e829af093ec99980e2004`
   - **Expected Result**: Full 3-arm (`base`, `part_a`, `part_abc`) paired median `ms/step` (`max over ranks` after 20 warmup steps) + 200-step `seed=0` `130M` parity + judge scoring under `torch.inference_mode()`. Report full Rule-12 table in `#07bb46e` and immediately submit Wave-2 Smoke `Job 11`.

3. **PRE-PACKED ON DECK (`Job 11`): Wave-2 (`Part A v5` + 3-Stage `pg_ctrl` Async AR Overlap + `A7` `_DIRECT_EMBED_STATE` Guard) 60s 8xH100 Smoke (`Rule 10`)**:
   - **Path**: `/workspace/sr54_a9_w2_smoke_v2.tar.gz` (`preflight.py` `10/10 PASS`, `budget.json`: `{"smoke": true, "test_time_adaptation": false}`)
   - **SHA-256**: `71b1bc3308ff2ffe813b5160322f08bae3c6e545f8e6b11616bfc1140ddf0b31`
   - **Hypothesis**:
     - `_scatter_and_sq_1d_kernel` (`sr54_comm_rs.py` `23259517...`) fuses `slab_sh -> opt.g_sh_buf` scatter (`ld.global.L1::evict_first.v4.b32` + `st.global.v4.b32`) with deterministic FP64 `(512,)` register `sq_muon` reduction in a single HBM pass (`870 MB` vs `2,295 MB` HBM traffic and `0 MB` vs `475 MB` temporary `.square()` allocation at `1.2B`; `ptxas -v -arch=sm_90a`: `0` spills, `72–80` regs across all shapes).
     - Per-bucket `spec.pack_done_ev` + 3-stage `pg_ctrl` async AR overlap in `optim_zero1.py` (`7116bd62...`) overlaps prefix scatter+norm (`90.4%` of Muon bytes) with `sq_head` async AR + `L0` tail RS, tail scatter+norm (`9.6%`) with `head_scalars` async AR, and `_adamh_sh2_c` + `prelaunch_head_ag_and_fold` with `sq_muon` async AR (`0.0` ULP vs Wave-1 across 8-rank FP32 & `TRITON_INTERPRET=1`).
     - Automatic `getattr(LEX, "_DIRECT_EMBED_STATE", None) is None` guard + `arm_backward_rs` alias in `optim_zero1.py:begin_backward_comm()` ensures `Area A7` (`LEX.begin_step_embed_grad`) + `Area A9` (`zero1_adam`) compose with `0.0` ULP on 8xH100 NCCL.
   - **Expected Result**: `ok: true` with `verify_bucket_pack_cuda` verifying both `_bucket_pack_grads_2d_kernel` and `_scatter_and_sq_1d_kernel` on SM90 hardware (`0.0` ULP), ~240+ clocked steps, all scorer checks green.

4. **PRE-PACKED ON DECK (`Job 12`): Wave-2 vs Wave-1 (`v10.3`) vs Stock 4-Shape Benchmark + `520M`/`1.2B` Drift-Cancelled `ABBA` + 200-Step `seed=0` Parity**:
   - **Path**: `/workspace/sr54_a9_w2_bench_parity_v1.tar.gz` (`preflight.py` `10/10 PASS`, `budget.json`: `{"test_time_adaptation": false}`)
   - **SHA-256**: `c43a3a8bf780c9f94c8d17796322921e3939e4cfbc9575388cbfcd1fae15cec4`
   - **Expected Result**: Paired 4-shape `base` vs `part_abc_w1` (`w2_fused_scatter=False`) vs `part_abc` (`w2_fused_scatter=True`) plus 4-arm `ABBA` (`w1_0 -> w2_0 -> w2_1 -> w1_1`) on `520M` & `1.2B` isolating exact Wave-2 `opt_ms` and `step_ms` speedups on top of `Unified v10.3`.
