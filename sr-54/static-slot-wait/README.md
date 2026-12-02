# Is the training consumer waiting for its producer?

Claim `6c23629`, baseline `sr-54/static-scan-replay@e0dcf480`, direct-write candidate `sr-54/static-slot-input@7461265b`. This is an external diagnostic; neither recipe changed. `rank_probe.py` wraps `StageLoader.next` and the ready queue's `get` inside that call, using monotonic host timestamps. No per-step logging, new CUDA sync, rank collective or injected consumer delay. Records written per rank after `train.main` returns. One unclocked warmup fetch is checked and excluded below; each training fetch makes exactly one ready-get. `get` includes Python/queue overhead, not just sleeping. Whole `next` includes get; do not add them. These are per-rank times, not a sum across ranks or GPU idle.

Two independent V1024 fits, 104 real train-only crops, D64, six CPU updates over two Gloo ranks. Settings/fixture adapted from the static-scan replay with one MKL/OMP thread and speedrun clock. All six logged loss/argument-NLL rows, tokenizer bytes, and 57 saved tensor byte strings match. Steps 2/3/1, 7168 scheduled tokens. Both chose raw on the same three train holdouts: 4.290682 raw vs 4.474480 EMA BPB, 1213 argument bytes. No dev reads or GPU timing.

| Recipe, rank | Initial fetch ready-get µs | Two stage-first gets, sum µs | Three within-stage gets, sum µs | All six gets, sum µs | All six whole next, sum ms |
|---|---:|---:|---:|---:|---:|
| Parent, 0 | 419.16 | 13.19 | 25.69 | 458.04 | 5.719 |
| Parent, 1 | 6.18 | 1194.49 | 27.21 | 1227.87 | 2.457 |
| Direct, 0 | 4.99 | 180.41 | 28.55 | 213.96 | 1.830 |
| Direct, 1 | 244.86 | 1172.60 | 30.85 | 1448.31 | 2.847 |

No training wait reduction established: the largest **per-rank sum** of six gets increased from 1.228 to 1.448 ms in this single serial pair. Most observed get time was at initial load/stage handoff, not the three within-stage calls. This does not contradict the unpaced T16K/32K stream test, and is not evidence of a GPU regression either: T256/512, only two ranks and three steady fetches on each. A native profile must distinguish host `next`, ready-get, previous-slot CUDA event wait, H2D enqueue and any resulting GPU gap; no such GPU profile here.

Repeat: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -IB /path/to/check.py NEW_RUN`. The attempt records all per-fetch times. Never package traces, probe scripts, crops, tokenizers or checkpoints. This branch is not an official train payload.
