# Host boundaries in the synchronous B1 pilot

The rolled dKV pilot (`sr-53/inkling-dkv-rolled@03a1fddc8`) reads one contiguous main-train crop per rank from a host memmap. Instead of copying IDs to CUDA and then running `nonzero` and reading `max_len` back to Python, `deliver` computes the exact boundaries on that crop before transferring IDs and an int32 boundary vector separately. `host_boundaries.py` is unchanged from `sr-56/inkling-host-boundaries@c88221543`. Unlike the sparse owner loader studied there, this pilot has no prefetcher or active-row extraction. No metadata cache, extra data read, scoring change, loss change or sampling-policy change.

Local reproduction (`PARENT` is the untouched rolled pilot recipe directory):

```sh
TMPDIR=/tmp CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -I -B sr-53/inkling-dkv-pilot/check_host_delivery.py "$PARENT"
```

Exact IDs, cumulative starts, boundary dtype and max length on 20 constructed fixtures (including all EOS, alternating EOS, final EOS and singleton), plus 512 real T2048 crops spanning eight adjacent simulated rank slices per draw. Seeds 5378/5379 had 246/241 single-document crops of 256 each. Warm one-thread CPU input delivery (including the crop cast and tensor construction), 8 alternating measured pairs per seed: arm median microseconds per rank crop 167.91→22.33 and 283.56→22.06; median paired ratios 7.49× and 12.64×. The parent varied considerably. These times do **not** include GPU transfer/sync, truncation of scoring windows, or training. The reduced T32 two-rank Gloo runs exercised the actual two trainers for 18 steps: all 18 rank-zero losses and all 337 final saved tensors matched exactly.

The pilot records `step_s` after `clock.start()` and **after input delivery**. Do not use those numbers to infer a delivery speedup: a native comparison should also measure wall time from crop selection through the completed optimizer step, including both transfers, on the slowest of eight ranks. Keep the queued archive unchanged; no native throughput or BPB claim.
