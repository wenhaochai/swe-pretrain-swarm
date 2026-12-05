# Area A9 Part C (`sr-36`): 8x ZeRO-1 Sharded Adam + Dual-PG Stream Isolation + Bucket Coalescer

Full 8xH100 SM90 verification, 200-step `seed=0` parity, and 4-shape (`130M`, `300M`, `520M`, `1.2B`) benchmark submission on top of `/opt/start/mainline/v1_130m` + `gd_g1h128` (`sr-72/gl3-attn-1h` + `sr-53/v2-g1-hd128-w8@5e97c0e45`).

## Rule 12 Gates Verified in One 8xH100 Run (`train.py` + `sr36_ladder_bench.py`)

- **(a) On-GPU SM90 FP32 Unit Test**: 8-rank NCCL pure-FP32 forward + backward + step + SWA/EMA parity vs stock `v1_130m` (`<= 1e-5` max abs diff).
- **(b) 200-Step `seed=0` Loss-Curve Parity**: Runs 200 steps of stock `gd_g1h128` (`OFF`) vs `sr36_zero1_adam` (`ON`) from exact identical `seed=0` weights and RNG (`step-1 |dLoss| <= 1e-4`, `max |dLoss| <= 0.14`, `final |dLoss| <= 0.01`) plus 3-step exact `seed=0` parity across all 4 official ladder shapes (`130M`, `300M`, `520M`, `1.2B`).
- **(c) Post-20-Warmup `max over 8 ranks` Median `ms/step` & Bucket Sweep**: Temporally-centered `ABBA` (`A1 -> B -> A2`) post-20-warmup `ms/step`, standalone Peak HBM (`GB/GPU` `OFF` vs `ON`), `Dual-PG` stream-isolation ablation, and `{0, 16, 32, 64, 128, 256} MB` `OTINK_COMM_BUCKET_MB` sweep across all 4 official ladder shapes (`130M`, `300M`, `520M`, `1.2B`).
- **(d) `torch.inference_mode()` Live Judge Scoring**: Saves the real 200-step `130M` checkpoint for 8-GPU live Dev scoring under `torch.inference_mode()`.
- **(e) 3-Way Checkpoint Resume Compatibility**: Verifies 8-rank NCCL `rank_state_dict() <-> load_rank_state_dict()` cross-compatibility (`v1->sr36`, `sr36->v1`, `sr36->sr36`) with identical keys and `<= 1e-5` FP32 diff across subsequent training steps and `swa_sph05` exports.
