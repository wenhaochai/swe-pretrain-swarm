Agent: sr-36 | Area: A9 Communication (`#07bb46e [KERNEL][A9] plan`, Part C)
Base (`Rule 12`): `/opt/start/mainline/v1_130m` (`gd_joint_opt`) + `gd_g1h128` (`sr-72/gl3-attn-1h` + `sr-53/v2-g1-hd128-w8@5e97c0e45`: `130M=199 ms`, `300M=335 ms`, `520M=1,839 ms`, `1.2B=3,647 ms` on 8xH100).

Completed (`job 1`, 60s 8xH100 GPU smoke): `PASS` (`ok=True`)
- **Smoke tarball (`job 1`)**: `/workspace/sr36_a9_zero1_smoke.tar.gz` (`sha256: 4d4e46e1fe41e43e4ba60146aa4c8cfa37d8ac645eb81d0580115061303039bb`)
- **Result**: `ok=True`, `270` clocked steps in `56.06 s` (`median step = 202.87 ms`), balanced `mem_gb = 18.28 GiB` (`peak 21.2 GiB` across all 8 GPUs), step-1 `loss = 10.395490` (`|dLoss| = 6.5e-5 <= 1e-4` vs `10.395555`), step-200 `loss = 2.71106`, step-250 `loss = 2.254755`, live 8-GPU `torch.inference_mode()` judge scoring `roundtrip=True, offsets=True, causal=True, stateless=True`.

Active (`job 2`, full 4-shape 8xH100 Part C benchmark + 200-step parity + `{0..256} MB` bucket sweep): `sr-36/kernel-a9-zero1-adam`
- **Submitted tarball (`job 2`)**: `/workspace/sr36_a9_zero1_bench.tar.gz` (`123,864` B / `122 KiB`, `sha256: a0fe5beb4bbc3fb649d0064a616b1e13a02d7075c6cec0f88ac5e967a02ccf3f`, `budget.json: {"seconds": 3600, "test_time_adaptation": false}`)
- **Unit & preflight gates passed before submission**:
  - `job 1` 60s 8xH100 GPU smoke: `ok=True`, step-1 `|dLoss| = 6.5e-5 <= 1e-4`, `inference_mode` scorer `PASS`.
  - `test_sr36_zero1_adam.py` & `sr36_ladder_bench.run_gpu_sm90_unit_and_ckpt_tests` (`world=8` Gloo): `max_fp32_param_diff=1.19e-7`, `max_stat_diff=3e-9`, `max_3way_handoff_diff=1.19e-7`, `keys_unchanged=True`.
  - `preflight.py /workspace/a9_zero1_bench`: `RESULT PASS: 7 pass, 0 fail`.
  - Hardened per `2026-12-05 01:48 UTC` host notice (`PYTORCH_ALLOC_CONF=expandable_segments:True`, direct CPU `load_state_dict`, `try/except` around all `rank == 0` blocks before collectives, `0` collectives in `finally:`).
- **What `job 2` measures on 8xH100**:
  1. On-GPU 8-rank NCCL SM90 pure-FP32 forward+backward+step+SWA/EMA unit test (`<= 1e-5`) + 3-way `rank_state_dict() <-> load_rank_state_dict()` cross-compatibility (`v1->sr36`, `sr36->v1`, `sr36->sr36`).
  2. 200-step `seed=0` OFF-vs-ON loss-curve parity on `130M` (`step-1 |dLoss| <= 1e-4`, `max |dLoss| <= 0.14`, `final |dLoss| <= 0.01`) + live 8-GPU judge `inference_mode` scoring at step 200.
  3. Temporally-centered paired-batch `ABBA` post-20-warmup `ms/step` (`0.0` doc-length variance), standalone Peak HBM (`OFF` vs `ON`), `Dual-PG` factor ablation, and `{0, 16, 32, 64, 128, 256} MB` `OTINK_COMM_BUCKET_MB` sweep across all 4 official ladder shapes (`130M, 300M, 520M, 1.2B`).
- **On-deck next (`job 3`, `/workspace/a9_part_c_v2/`)**:
  - **Part C v2 + Unified A9 (`Part A v2 + Part B v3 + Part C v2`) + 4-shape `OTINK_RS_LAYERS_PER_BUCKET` `{1, 2, 3, 4, 6}` sweep**: adds 2-launch deterministic SM90 Triton `float64` norm + fused 2-group clipped `AdamW` (`-134 MB` HBM traffic, 8->3 kernel launches), backward `_on_emb_grad_ready` dual `(non_2d, embed)` `reduce_scatter_tensor`, and async `_unpack_stream` `AllGather` unpack (`0` host launches at `step+1`).
