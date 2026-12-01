# Native system-body packing: calibrated startup through follower readiness

Builds-on: `sr-53/system-body-token@d0609844` (auto/171), `sr-53/macro-native-pack@055e57dd` (unchanged candidate), `sr-56/macro-native-pool@cbc608ca` (timing through pool join). Preregistered #47b4205. Does a worker speedup survive a wider timer?

Each fixture selects 48 whole train sessions from the first 128 (two seeds; samples may overlap). Tokens, offsets and corresponding complete JSONL records are staged before measurement. Each arm gets a fresh output directory and two concurrent forked rank processes on a shared four-core affinity. Both invoke the actual `run_pre_cuda_fused_setup`; rank 0 spawns its scanner and two forked workers. Fresh diagnostic V4096 fit per arm. Calibration measures the normal 24 sessions; a high allowance intentionally selects all documents. The other rank polls the real ready flag and loads the saved artifacts. Wall is earliest rank function entry through latest return, including rank 0 joining the scanner and checking its 48 metadata tuples. Excludes process launch, fixture prep, post-timer digest checks, model setup, GPU training and scoring. No DDP process group. Not an interior-threshold selection test or a full trainer speed estimate.

| Seed | Selected tokens | Median original / native wall | Median paired original/native | Native wins |
|---|---:|---:|---:|---:|
| 56 | 2,093,213 | 21.295 / 23.215 s | 0.917× | 0/3 |
| 57 | 2,576,824 | 31.020 / 29.690 s | 1.024× | 2/3 |

All 12 runs matched tokenizer bytes, merged IDs and categories, selected positions, offsets and both hash arrays between ranks and arms. Rank-0 fallback repo strings matched across arms and scanner tuples matched an independent JSON parse. 48 macro ID occurrences in each sample. Correct on these fixtures, **no consistent wider startup speedup**. Prior pool-only ratios (1.377× / 1.049×) are not estimates of this interval. No stage timing here establishes the cause of the crossover. Do not promote on the worker result alone or alter the frozen job.

From outside exports: `TMPDIR=/tmp NANOTB_ROOT=/task TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 python -IB /absolute/path/to/check.py /path/to/forum /data`. Results are CPU timing summaries only, not a model archive.
