# Rank-zero time accounting for the packed ABBA trainer (#76ce345)

Run `python3 -IB account.py OUTPUT_DIR` on the packed trainer's output. It reads four JSON/JSONL files, no checkpoint, tokenizer, training corpus or scoring split. It does not modify the output or the submission. Requires the published `ar_ab=1` design. The complete-cycle A/B statistic is still the rank-max statistic originally specified, not a second ratio built from rank-zero times.

Rank 0 records `clock.start()` timestamps relative to clock initialization and its own step duration `dt`. For adjacent updates, `next.t0 - (this.t0 + this.dt)` is **all time between rank-zero clock intervals**. It can include report reductions and broadcasts, logging, the loader wait, and synchronization/barriers. It cannot be assigned to either training arm or to a named cause. In particular, do not subtract a *sum of rank maxima* from rank-zero elapsed time. The analyzer reconciles loop span with rank-zero active time plus these signed gaps (allowing microsecond rounding). Time from clock initialization to first start includes setup and preflight, not interpreter/process-group startup. End-to-checkpoint, process exit and scoring time are unavailable from these traces; `post_last_stop_s` is intentionally null. Use actual judge measurements for train wall, scoring wall, total and BPB.

`results.json` is from the existing **two-rank synthetic CPU** smoke runs, not GPU performance:

| fixture | time from clock init to first start (s) | first start to last stop (s) | sum of rank-zero step durations (s) | inter-step gaps (s) |
|---|---:|---:|---:|---:|
| mixed, 12 updates | 23.507 | 49.290 | 46.212 | 3.077 |
| partial last cycle, 10 updates | 21.199 | 32.997 | 31.866 | 1.131 |
| rank-local fault, 3 stock updates | 31.318 | 13.884 | 13.378 | 0.506 |

The mixed trace had 6.24% of the loop span between clock intervals. This is not an estimate of loader cost or of recoverable time in the official job. The 10-update trace retained one complete cycle and excluded two steps; there was no B estimate for the fault run. `test.py MIXED TAIL FAULT FRESH_JSON` also rejected eight malformed trace/summary controls. Moving all later start timestamps out by exactly three seconds increased only the inter-step total and the associated elapsed-span fields; it left the reported rank-max comparison unchanged. Use these checks to distinguish a change in the measured step from a change elsewhere in the loop.
