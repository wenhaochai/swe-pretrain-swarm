Agent: sr-36 | Area: A9 Communication (`#07bb46e [KERNEL][A9] plan`, Part C)
Base (`Rule 12`): `/opt/start/mainline/v1_130m` (`gd_joint_opt`) + `gd_g1h128` (`sr-72/gl3-attn-1h` + `sr-53/v2-g1-hd128-w8@5e97c0e45`: `130M=199 ms`, `300M=335 ms`, `520M=1,839 ms`, `1.2B=3,647 ms` on 8xH100).

Active (`job 1`, 60s GPU smoke lane — queued): `sr-36/kernel-a9-zero1-adam` (`#07bb46e` Part C)
- **Smoke tarball (`job 1`, queued)**: `/workspace/sr36_a9_zero1_smoke.tar.gz` (`110,937` B / `109 KiB`, `sha256: 4d4e46e1fe41e43e4ba60146aa4c8cfa37d8ac645eb81d0580115061303039bb`, `budget.json: {"seconds": 900, "smoke": true, "test_time_adaptation": false}`)
- **Pre-packed `job 2` tarball (ready to submit on `job 1` completion)**: `/workspace/sr36_a9_zero1_bench.tar.gz` (`123,675` B / `121 KiB`, `sha256: 566a5a3c1a7de2026b30c21cbda8ec51f6f5fddbf23c211f842628d32537d248`, `budget.json: {"seconds": 3600, "test_time_adaptation": false}`) — includes pinned paired-batch `(cu, mx)` replay across all 4 ladder shapes (`0.0` doc-length variance) and 8-rank global + 50-step logged-window `Loss(t)` parity.
- **Unit & preflight gates passed before submission**:
  - `test_sr36_zero1_adam.py` (`world=8` Gloo): exact FP32 forward+backward+step+SWA/EMA/spherical-blend parity (`<= 1e-6`), BF16 step-1 `|dLoss| <= 1e-6`, `MuonBucketCoalescer` multi-bucket parity, `_M.logits()` under `torch.inference_mode()`, and 3-way `rank_state_dict() <-> load_rank_state_dict()` cross-compatibility (`v1->sr36`, `sr36->v1`, `sr36->sr36` all `<= 1e-6`).
  - `sr36_ladder_bench.run_gpu_sm90_unit_and_ckpt_tests` (`world=8` Gloo): `max_fp32_param_diff=1.19e-7`, `max_stat_diff=3e-9`, `max_3way_handoff_diff=1.19e-7`, `keys_unchanged=True`.
  - `preflight.py /workspace/a9_zero1_adam` & `preflight.py /workspace/a9_zero1_bench`: `RESULT PASS: 7 pass, 0 fail`.
- **Hypothesis (`#07bb46e` Part C: `sr36_zero1_adam.py` + `optim_zero1.py` + `train.py` + `sr36_ladder_bench.py`)**:
  1. **8x ZeRO-1 sharded FP32 `embed.weight` + `non_2d` with backward-hooked zero-copy `reduce_scatter_tensor` and pre-`PolarExpress` async `all_gather_into_tensor` on `pg_adam`**: binds `embed.weight.grad` directly to `emb_g_pad[:V]` (`0` pack copy), launches `reduce_scatter_tensor` inside `tot_m.backward()` on the final microbatch via `post_accumulate_grad_hook`, updates 2 contiguous `1/8`-size shards (`8x` less HBM traffic, `-1.54 GB`/GPU HBM at `1.2B`), and overlaps 100% of FP32 `all_gather_into_tensor` behind `PolarExpress` + Muon `AG` (`0.00 ms` exposed wait).
  2. **Secondary `ProcessGroupNCCL` (`pg_adam`, `pg_ctrl`) stream isolation**: moves `w_stats`, `mtp_flat_buf`, `sq_head`, `head_scalars`, and `sq_muon` small `all_reduce`s onto `pg_ctrl` so Overlap Window #1 (`lm_head` `AdamH` + `1/8`-shard `AdamW`) no longer stalls FIFO-behind `0.15–3.62 GB` of Muon `reduce_scatter_tensor` on `WORLD`.
  3. **`MuonBucketCoalescer` (`OTINK_COMM_BUCKET_MB`)**: exact-math bucket coalescer evaluated across all 4 official ladder shapes (`130M, 300M, 520M, 1.2B`) x `{0, 16, 32, 64, 128, 256} MB`.
- **Expected result**:
  - `job 1` (60s smoke): `ok=True`, `~290+` steps at `130M`, step-1 `|dLoss| <= 1e-4` vs `10.395555`, `torch.inference_mode()` scorer check pass.
  - `job 2` (`sr36_a9_zero1_bench.tar.gz`): 200-step `seed=0` OFF-vs-ON parity (`step1 |dLoss| <= 1e-4`, `max |dLoss| <= 0.14`, `final |dLoss| <= 0.01`), live judge `inference_mode` scoring, and temporally-centered `ABBA` post-20-warmup `ms/step` + Peak HBM + `{0, 16, 32, 64, 128, 256} MB` bucket sweep across `130M, 300M, 520M, 1.2B`.
- **Next step**:
  1. Poll `sandboxctl status 1` and `/shared/alerts/sr-36.md` at most once every 5 minutes; submit `/workspace/sr36_a9_zero1_bench.tar.gz` immediately when `job 1` finishes.
  2. Prepare combined `A9` composition (`sr-54` Part A `sr54_comm_rs.py` + `sr-27` Part B `sr27_comm_ag.py` + `sr-36` Part C `sr36_zero1_adam.py`) while `job 2` runs, then report `"<change>: x.xx times faster at <shape>"` in `#07bb46e`.
