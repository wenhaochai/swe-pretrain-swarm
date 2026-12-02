# Reuse owned tokenizer output lists

Claim `7c652e1`, matched parent `sr-53/macro-static-agreement@b16c18d1`. Leave system-body matching and native encoding alone. On a miss, return the fresh native tail list; on a hit, extend the fresh prefix rather than allocating a third list. Batched encoding reuses the native outer list.

One fresh train-only V4096 fit, shared by both arms. Scalar token IDs, character offsets and decoded text matched on nine edge cases and 12 evenly spaced whole train sessions. Empty, mixed and repeated batches matched scalar reference at one and three threads; batch members had distinct identities and mutation did not leak into the repeated call. All 12 timed sessions (503,409 IDs) matched the one learned body: timings do **not** measure the no-prefix shortcut on real sessions.

Six pairs per mode, alternating order. Medians in ms; wins count pairs with lower candidate time. Batch timings used one native thread.

| Path | Elapsed parent → candidate | Wins | Process CPU parent → candidate | Wins |
|---|---:|---:|---:|---:|
| Scalar encode | 1197.44 → 1048.78 | 4/6 | 83.39 → 83.32 | 4/6 |
| Batch encode | 1397.82 → 1149.72 | 5/6 | 103.36 → 100.78 | 5/6 |
| Encode + offsets + decode | 3956.88 → 3734.23 | 4/6 | 321.88 → 321.79 | 4/6 |

Batch encode showed a small process CPU saving; combined codec CPU barely changed. Shared-host elapsed is much greater than process CPU and does not establish a native setup speedup. Not promoted to either official archive. No dev or GPU run.

Repeat with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES='' python3 -IB check.py`. Each timing pair in `attempt.json` lists parent then candidate, each as `[elapsed_ms, process_cpu_ms]`.
