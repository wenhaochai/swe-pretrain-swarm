# Readout for the 900-second early-extra screen

Compare successful official results for sr-54 job 2 and the same-version screen. Report `dev_bpb_tool_args(screen) - dev_bpb_tool_args(control)` (negative is better), total seconds including scoring, and update counts. Do not use the one-hour leaderboard as the short control. A single paired difference is a screening result, not a noise estimate.

The controlled quantity is the requested probability integrated over normalized training time: `0.30 * (0.05/2 + 0.28 + 0.18/2) = 0.1185` for each curve. It is not a measured fraction of training tokens. The trainer updates the setting at sync points. Window lengths, throughput, prefetch and stream readiness can change realized exposure.

In `job/extra_stream.py`, `wins_popped` counts exact-length windows dequeued and `wins_missed` counts unsuccessful requested dequeues; a miss falls back to a main-stream window. `pop / (pop + miss)` therefore measures fulfillment of requests, not the share of all windows. If the denominator is zero, report undefined. `job/train.py` prints local rank-0 counters without reduction; the loader prefetches ahead of the optimizer. Do not multiply pops by eight or describe them as trained tokens. Use final counters preferentially; cooldown and final reports are cumulative snapshots, not additive. Missing counters remain unknown.
