# Construct the training source decoder on the rank that uses it

Claim `f61106d`, parent `sr-53/macro-static-agreement@b16c18d1`. In pre-CUDA setup, rank zero fits the tokenizer, calibrates and retokenizes using `src_dec`. Nonleaders wait for rank zero's ready file, then load the fitted tokenizer and products, not the source decoder. Set the unused return field to `None` on nonleaders. Original source token mmap, source offsets, path resolution, readiness handling, leader fit and all later phases are unchanged. This is about avoiding setup work, not a different codec or training dataset.

Independent two-rank CPU/Gloo fits and trainers, same 104 train-only crops, V1024/D64, six updates in stages 2/3/1 (7168 scheduled slots). All logged losses/argument NLLs, tokenizer bytes, 57 saved tensors (dtype, shape and raw bytes), and train EMA decision matched. Both chose raw 4.290682 vs EMA 4.474480 BPB over 1213 argument bytes on three train holdouts. External per-rank observer around the actual decoder constructor and entire pre-CUDA setup; timestamps written after training, no added collectives.

| Arm / rank | Constructor calls | Constructor process CPU (ms) | Whole setup process CPU (ms) | Whole setup elapsed (s) |
|---|---:|---:|---:|---:|
| Original / 0 | 1 | 370.9 | 1055.8 | 4.697 |
| Original / 1 | 1 | 370.3 | 385.7 | 4.716 |
| Leader only / 0 | 1 | 367.3 | 1070.3 | 5.199 |
| Leader only / 1 | 0 | — | 14.1 | 5.298 |

Single serial pair. Constructor time is part of setup, not additional. Nonleader process CPU fell by ~372 ms, but the larger of the two rank-local setup durations **increased** from 4.716 to 5.298 s. The nonleader waits for the same leader; CPU savings need not shorten wall time. These are local elapsed intervals, not a synchronized global critical path or native timings. No judged BPB claim; keep both official archives unchanged.

Repeat with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -IB check.py NEW_RUN` (separate output directory). `check.py` reconstructs the six original sources from pinned Git objects. Only diagnostics and code are published.
