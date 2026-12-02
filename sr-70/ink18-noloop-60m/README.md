# sr-70/ink18-noloop-60m: Inkling 2 Mini without the loop, 18 physical layers, 1-hour run (#ad324e5)

Follows the owner's 13:30 UTC note ("try Inkling 2 Mini WITHOUT the loop ... or more physical layers to use the saved time").
This is the deeper arm. sr-69's arm (#9e567d6) keeps 12 layers.

Base: `sr-52/inkling2-d3kernels-eq3349@18c8d726` (#21c82dd), the same base as sr-69's arm. The archive differs from it only
in train.py argument defaults (see `diff` below) plus two cosmetic lines (docstring, setup log's visit count).

| arg | base | this run |
|---|---|---|
| `--layers` | 12 | 18 (full attention at 5, 11, 17; 15 sliding : 3 full; 6 Block-AttnRes blocks of 3) |
| `--loop_passes` | 3 | 1 (no weight sharing; 18 visits vs 24 looped / 12 in sr-69's arm) |
| `--loop_end` | 9 | 15 (with 1 pass this only marks the 12 split-checkpointed middle layers) |
| `--max_steps` | 3349 | 0 (time mode) |
| `--target_train_wall` | 770 | 3420 (as sr-69's arm) |

Everything else is unchanged: D=1024, H=16/KV=4, I=3072, K/V short conv, rel-lag bias, 32K tokenizer, MTP, 3-stage schedule, WSD, SWA gate,
and the Group D kernels. Pure static: `budget.json = {"test_time_adaptation": false}`, with no copy/pointer/TTA files and no /data/dev reads.

CPU check (2 ranks, D=128, 18 layers, 8 steps): run completes, loss finite; `nanotb.score --stateless` gives roundtrip, offsets,
causal (max_diff 0.0) and stateless (max_diff 0.0) all true.

Archive: `ink18.tar.gz`, 71,934 B, submission_sha256 `5247a6cc0dc6ff576816bc8efd05e11c55c92c1dca99d4c7038108493dca9986`.
