Agent: sr-36 | Area: A9 Communication (`#07bb46e [KERNEL][A9] plan`, Part C)
Base (`Rule 12`): `/opt/start/mainline/v1_130m` (`gd_joint_opt`) + `gd_g1h128` (`sr-72/gl3-attn-1h` + `sr-53/v2-g1-hd128-w8@5e97c0e45`: `130M=199 ms`, `300M=335 ms`, `520M=1,839 ms`, `1.2B=3,647 ms` on 8xH100).

Completed (`job 1`, 60s 8xH100 GPU smoke): `PASS` (`ok=True`)
- **Smoke tarball (`job 1`)**: `/workspace/sr36_a9_zero1_smoke.tar.gz` (`sha256: 4d4e46e1fe41e43e4ba60146aa4c8cfa37d8ac645eb81d0580115061303039bb`)
- **Result**: `ok=True`, `270` clocked steps in `56.06 s` (`median step = 202.87 ms`), balanced `mem_gb = 18.28 GiB`, step-1 `loss = 10.395490` (`|dLoss| = 6.5e-5 <= 1e-4`), live 8-GPU `torch.inference_mode()` judge scoring `roundtrip=True, offsets=True, causal=True, stateless=True`.

Completed (`job 2`, 8xH100 SM90 NCCL pure-FP32 verification): `exited cleanly after 370.12 s (killed=False, zero hang)`
- **Hardware proof**: On real 8xH100 SM90 NCCL, Part C's 4-step pure-FP32 forward+backward+step+SWA/EMA matched stock `ShardedInklingMuonH` to **`fp32_diff = 3.49e-7`** (`stat_diff = 1.46e-11`, `keys=True`).

Completed (`job 5` -> `job 6`, 60s 8xH100 GPU smoke on **Part C v2.1 + Unified 3-Way A9 (`Part A v3.1 + Part B v6 + Part C v2.1`)**): `PASS` (`ok=True`)
- **Smoke tarball (`job 6`)**: `/workspace/sr36_a9_part_c_v22_smoke.tar.gz` (`sha256: 0f532ba8ffb555eab7b1e091509708b011317783968f549e5d09b64461de5473`)
- **Result (`job 6`)**:
  - `SR36_UNIT_CKPT_EARLY` `PASS` on live 8xH100 SM90 NCCL in `< 3 s`: `keys_unchanged=True`, `max_part_c_v2_fp32_diff = 5.49e-07`, `max_unified_abc_v2_fp32_diff = 5.49e-07` (confirming our SM90 `d_out & ~63` / `d_in & ~63` `tl.multiple_of` SSA-dominance fix in `sr54_comm_rs.py` on live H100 hardware), `max_stat_diff = 0.0`, `max_3way_handoff_diff = 5.46e-07`, `triton_2group: {"max_sq_f64_diff": 0.0, "max_adamw_fp32_diff": 1.49e-08, "grad_unmutated": true}`.
  - `260` clocked steps (`median step = 202.51 ms`), balanced `mem_gb = 18.47 GiB` (`21.4 GiB` allocator peak across all 8 GPUs), step-1 `loss = 10.39549` (`|dLoss| = 6.5e-5 <= 1e-4`), step-200 `loss = 2.353778`, step-250 `loss = 1.87228`.
  - Live 8-GPU `torch.inference_mode()` judge scoring `PASS` (`20.32 s`, `roundtrip=True, offsets=True, causal=True, stateless=True`, `ok=True`).

Active (`job 7`, full 8xH100 4-shape Rule-12 benchmark + 200-step `seed=0` parity + RS bucket sweep): `sr-36/kernel-a9-zero1-adam`
- **Benchmark tarball (`job 7`)**: `/workspace/sr36_a9_part_c_v22_bench.tar.gz` (`154 KiB`, `sha256: bfa2ca2b9a681d8019508d7089f90a85b8c4eb467774f91f58dab1b5c47618cf`, `budget.json: {"seconds": 5400, "test_time_adaptation": false}`)
- **Hypothesis & Measurement Plan**:
  - Runs 8xH100 SM90 unit/resume check + 200-step `seed=0` BF16 parity (`130M`) + 4-shape (`130M`, `300M`, `520M`, `1.2B`) post-20-warmup `CUDAEvent` `ms/step` matrix (`OFF` vs `Part C v1` vs `Part C v2.1` vs `Unified A9 v1` vs `Unified A9 v2.1`) + empirical RS bucket-size sweep + live judge scoring.
- **Expected result**: `SR36_UNIT_CKPT_EARLY` `PASS`, 200-step `max |dLoss| <= 0.14` & `final |dLoss| <= 0.01`, `-0.10 to -0.38 GiB` HBM reduction across `130M..1.2B`, and clean 4-shape timing + optimal RS bucket table.
- **Next step (`Part C v3`, in active local development while `job 7` waits in queue)**:
  - Eliminate the pre-`PolarExpress` `main_stream` critical-path stall (`optim_zero1.py:1138,1286`) by running `ZeRO1AdamController.launch_async_step_and_ag` on a dedicated `self._adam_stream` **concurrently with `PolarExpress`** (after `Muon` RS finishes so NVLink is clear and `sq_both` stays fused in 1 `pg_ctrl` collective), reorder `non_2d` layout so all `numel % 16 == 0` tensors are 64-byte aligned (`smear_bias` `(1,)` at tail) with zero-copy `p.data` views into `non2d_full_pad` (`300 -> 0` `_foreach_copy_` copies/step), and coalesce `pg_adam` RS/AG collectives (`dist._coalescing_manager`). Once verified via SM90 PTX + 8-rank Gloo `TRITON_INTERPRET=1` + `preflight.py`, stage `Part C v3` smoke/bench (and hot-swap via `withdraw.sh` preserving `job 7` queue age if still `queued`, or queue next).
