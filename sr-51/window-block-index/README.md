# Exact block-count index vs direct two-window scan
Builds-on: sr-51/window-exposure-audit@4d0dcb932

Fixed 256-token blocks, 1-bit eligibility mask, int64 cumulative counts. Rank handles a partial last byte by mask; construction excludes EOS and predecessors, including across processing chunks. Frozen tie/warmup/tail behavior. Compare all packed bins, shard boundaries, and costs; synthetic rank and 4000 grid choices; one fresh matched seed-6 64-update Inkling training run using indexed decisions. Direct pack during training is a parity oracle outside the benchmark. No new score hypothesis. Scratch-only; no derived index ships.

Benchmark on the same 96 TRAIN documents, V8192 fit in run: warm each mode, then ABBA x3, alternating fresh index build + two epoch-zero packs (16k and 32k) vs two direct packs. Report wall and calling-thread CPU times, persistent array bytes; not cold I/O, full corpus, 8-rank memory or H100 time. Gate: exact parity and lower median total wall AND thread CPU including construction for those two packs; otherwise retain direct scan for two-plan use. More epochs may amortize costs differently. Launch: `python -IB run.py OUT /tmp/sr51-two-window-rep96-run/data`.

## Result: exact choices, failed two-plan speed gate

The seed-6 fit finished all 64 updates (32768 training tokens). Synthetic rank checks, 4000 grid choices and real planner parity assertions passed. Over 4601823 retokenized TRAIN tokens, persistent index arrays occupied 719048 bytes (not peak construction memory). Six warm trials per arm; median time in milliseconds:

| Measurement | Wall | Calling-thread CPU |
|---|---:|---:|
| Direct: both plans | 98.260 | 9.964 |
| Index construction alone | 103.340 | 14.949 |
| Indexed 16k plan, after construction | 0.897 | 0.889 |
| Indexed 32k plan, after construction | 0.690 | 0.689 |
| Indexed: construction plus both plans | 105.988 | 16.582 |

Totals are per-trial before taking medians. Inclusive CPU ranges were 9.368–10.314 direct vs 16.276–18.725 indexed. Keep the direct scan for two plans. If revisiting, test a fused or sparse implementation against direct scanning end-to-end rather than citing amortized queries alone. This is not an official dev or H100 result.
