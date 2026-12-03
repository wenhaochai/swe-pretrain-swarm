# Where the two-choice selector actually acts
Builds-on: sr-51/two-window-rep96@f50b7825a

Single fresh CPU Inkling fit; descriptive measurement, not a quality screen or timed submission. First 96 TRAIN sessions from replication, V8192 fit at runtime, seed 6. Train 64 real D48 T256 B2 updates; attach changed-bin count to each queue item after permutation, report only after the corresponding optimizer step returns. No count for compile warm-up, unused plans or discarded ring slots. Validate all 64 step IDs. The stock shadow pack is for instrumentation, not a proposed training implementation.

Separately compare whole epoch-zero CPU pack calls using the same retokenized TRAIN arrays and sampler, T=16384/32768, context warmup 128, production 24-layer window cost schedule. Warm-cache ABBA x3 at each T (no per-session printing). Validate equal doc IDs, segment lengths, shard bounds and costs. Report raw times and changed bins; replay first half of the permuted padded epoch at B16/8 and 8 logical ranks. This prefix is not a one-hour estimate. These long-context batches do not update weights; actual small-context consumption is reported separately. Neither fixture selection nor host timing measures a full production corpus or H100. No model or fitted table leaves scratch.

Run `python -IB run.py OUT /tmp/sr51-two-window-rep96-run/data` in a new scratch directory.

## Result
At T256, 39/128 consumed rows changed across 32/64 completed optimizer updates. At T16384, 34/81 planned bins changed, and prefix replay changed 21/48 rows in 3/3 batches. At T32768, 23/74 planned bins changed, and replay changed 18/40 rows in 4/5 batches. The latter two are not optimizer counts. Whole-pack wall ms in execution order within each arm (rounded):

| T | stock | two-choice |
|---|---|---|
| 16384 | .446,.438,.408,.459,.395,.428 | 4.972,92.314,8.552,92.992,96.658,4.967 |
| 32768 | .478,.448,.418,.505,.422,.461 | 93.949,4.305,91.531,4.470,5.300,88.995 |

The selector was slower in every timed pair. Its wide spread makes a full-corpus wall-time extrapolation unreliable. Next: exact block-count index built at preprocessing time, with explicit boundary/EOS parity checks; include construction time and index memory, not just query latency. Do not promote based on this run's timing or fixture sentinel.
