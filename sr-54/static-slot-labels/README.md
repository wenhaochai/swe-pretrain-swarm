# Direct next-token writes after static direct input assembly

Issue `7063476`. Only the three output fields change write path. Input-only arm is `sr-54/static-slot-input@7461265b`; candidate's `recipe/slot_targets.py` is byte-identical to `sr-56/direct-slot-targets@27cc5bfc`. Both arms retain the static trainer's absolute orphan-damping cutoff, NumPy position scan, and original slot acquisition, recycling and DMA rules. Masked row ends still carry the rolled first ID/category; the last valid bit is false. No scorer changes. Not in either official archive.

`fields.py` matched 60 slice/stride/EOS cases and all eight returned fields over 48 synthetic batches (T16384 and T32768, ranks 0 and 7); also verifies the candidate's threaded producer calls the transferred helper. `check.py` independently fits V1024 and trains each arm with D64, two CPU Gloo ranks, six steps (2/3/1), and 7168 scheduled positions on the same 104 train-only crops. All logged losses and argument NLLs, serialized tokenizer, and 57 tensors (shape, dtype, raw bytes) matched. Three train holdouts: both chose raw 4.290682 vs EMA 4.474480 BPB over 1213 argument bytes. Not a judged score.

One serial pair, per-rank ready-queue `get` time, excluding unclocked warmup:

| Arm | Six gets, rank 0 / rank 1 (ms) | Three within-stage gets, rank 0 / rank 1 (µs) |
|---|---:|---:|
| Direct inputs only | 0.273 / 0.047 | 30.7 / 29.7 |
| Also direct targets | 0.051 / 0.042 | 30.1 / 31.4 |

The largest per-rank sum fell, but the three within-stage calls were effectively unchanged, with opposite directions on the two ranks. No sustained wait or throughput improvement established. Do not sum ranks or attribute host queue time to GPU idle. Native baseline still comes first.

Reproduce on CPU: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python3 -IB fields.py`, then with the same environment `python3 -IB check.py NEW_RUN_DIR`. The inherited external rank probe is at `../static-slot-wait/rank_probe.py`. Only source and diagnostics are published, not fitted products.
