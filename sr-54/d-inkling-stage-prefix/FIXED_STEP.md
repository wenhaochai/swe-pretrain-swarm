# Does the checkpoint change pay for setup?

At the step counts of `nanotb/364`, the S2 and S3 changes together would save **156 s before extra setup** if their cycle-median update times from `nanotb/421` carry over. S1 gets zero assumed improvement because the returned tail contains no S1 timing. This is not a measured end-to-end speedup, an uncertainty bound, or a BPB forecast.

| Stage | Parent updates | Difference of arm medians (ms) | Gross savings (s) | Eligible cycles favoring candidate |
| --- | ---: | ---: | ---: | ---: |
| S2: six to zero | 2572 | 36.54825 | 94.00 | 10/12 |
| S3: six to two | 815 | 76.29550 | 62.18 | 6/6 |

Reproduce with `wall_break_even.py <parent-attempt.json> --delta-ms 0 36.54825 76.2955 --extra-seconds 0`. The within-cycle median A-minus-B differences were 38.03 and 68.53 ms, respectively; using those instead yields about 154 s gross. Cycles share a training trajectory and are not independent replications.

**Decision:** keep the 62 GiB guard. If S3 must fall back to six on both arms, credit it with zero savings: that leaves about 94 s, not 156 s, to cover additional probing/compilation. Measure setup and official total on a production run before claiming a net win. Job 1 tests the separate question of memory vs time at a fixed prefix; its measurements must not be counted as checkpoint-policy savings.
