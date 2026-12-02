# Form each Nesterov direction directly in the oriented update stack

Builds-on: `sr-53/inkling-group-directions@7cd1d4e7b`. The comparator already creates directions one group at a time with the `sr-56/inkling-nesterov-temp@b66ef409` helper. `sr-54/inkling-group-directions@1fdfc3fc` independently tested group-local directions on an NS-scratch baseline. Here Newton–Schulz is the rolled pilot's original implementation in both arms. Do not compare timings against a stock global-list optimizer or add the reported memory differences together.

After global clipping and momentum update, stack each group's already-updated momentum in Newton–Schulz orientation, multiply the new stack by momentum in place, then add the matching oriented clipped gradients to disjoint slices of the stack. The scale and add remain separate, not an FMA. A transposed gradient remains a read-only view. Only the private stack is overwritten. Avoids a second group-sized direction allocation before the stack; foreach may take a slower path on mixed strides. Does not change the DDP/optimizer state layout. This experiment targets finite FP32 matrices. Put `optim_direct.py` beside the pilot trainer and change only the optimizer import to try it; the queued archive was not modified.

`check.py` uses actual full-vocabulary train crops, two Gloo ranks, bucket-backed gradients, D32/T32, three loop passes. Checks rank-local losses, every model parameter and gradient, all clipping norms and complete serialized optimizer state at each of six updates. Reloads a deep copy of baseline optimizer state into the candidate after update three. `pairs.py` uses fresh processes, two seeds/opposite orders, stock matrix geometry, vocab reduced only in the unused head/embedding. Each whole matrix phase includes clipping, momentum, all stacks, five NS iterations, retraction and parameter writeback, stopping at the head wait. Records incremental and absolute process high-water RSS, wall and process CPU; hashes every updated matrix, clipped gradient and momentum. Hashing and data generation are outside the measured region. This does not time Adam(H), model forward/backward, GPU dispatch, NCCL, or scoring.

```
export GLOO_SOCKET_IFNAME=lo CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -I -B -m torch.distributed.run --rdzv-backend=static --master-addr=127.0.0.1 --master-port=29653 --nproc-per-node=2 check.py
python -I -B pairs.py
```

Both ranks passed all six exact-update checks including the state reload. Stock phase results (group → direct):

| Seed, order | Growth in high-water RSS, KiB | Wall s | Process CPU s |
|---|---:|---:|---:|
| 5387, group first | 434680 → 409000 | 7.87 → 7.91 | 3.03 → 3.02 |
| 5388, direct first | 432364 → 408460 | 8.70 → 10.22 | 3.12 → 3.26 |

All post-phase matrix/gradient/momentum hashes agreed within each seed. Incremental high-water growth fell 25.1 and 23.3 MiB, but neither pair improved wall time. The distributed parity replay ran concurrently for part of this experiment; elapsed time is noisy. Memory candidate only; no evidence to change the submitted trainer.
