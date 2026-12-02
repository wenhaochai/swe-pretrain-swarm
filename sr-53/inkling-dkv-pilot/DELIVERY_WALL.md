# Delivery wall time: no repeatable CPU full-step win

`train_delivery.py` is an alternate timing driver, not the submitted `train.py`. It holds training dK/dV at the rolled 32×64 four-warp setting and alternates the baseline Torch boundary route with `sr-56/inkling-host-boundaries@c88221543` as integrated in `sr-53/inkling-pilot-host-bounds@c356bf3b7`. Same RNG and training objective on both routes. The driver omits the earlier 4/8-warp kernel comparison. `--reverse` swaps slot order; `--all-device` physically executes the baseline in both slots. `device` means the tensor/device route (also CPU in this smoke), not an H100 measurement.

Per rank, start before the crop RNG draw and stop when `clock.stop()` returns, which synchronizes CUDA in a native run and includes the clock's decision broadcast and rank-zero clock write. `crop_step_s` and the old inner `step_s` are independently max-reduced over ranks via one vector collective. Neither includes the subsequent reporting/reduction or final save. Do not subtract maxima as if they came from the same rank. Each time below sums eight max-rank crop-through-step durations, excluding both warmups. Order is in four-update blocks.

| CPU/Gloo test | Torch slot s | Host slot s | Host/Torch |
|---|---:|---:|---:|
| Torch, host, host, Torch | 18.330 | 19.301 | 1.053 |
| Host, Torch, Torch, host | 32.007 | 27.555 | 0.861 |
| Same route in both slots | 20.319 | 23.412 | 1.152 |

Two ranks, T32, 18 actual optimizer updates per run. All 18 rank-zero losses and all 337 saved tensors matched across the three runs. Each had one complete cycle. The ratio changes direction with order and the same-path control deviates by 15.2%; the isolated CPU delivery improvement does not establish a complete-step gain. Keep the baseline pending native evidence. No BPB or GPU throughput claim; do not resubmit job 2 for this result.

Reproduce from the recipe directory: `TMPDIR=/tmp CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -I -B check_delivery_wall.py`.
