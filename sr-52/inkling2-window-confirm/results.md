# Equal-update short-window gain did not replicate

| Seed | Stock W24/E24 | W24/E12 | Short W12/E12 | Short minus W24/E12 |
|---:|---:|---:|---:|---:|
| 83 | 2.47514449 | 2.44706538 | 2.43293413 | -0.01413126 |
| 149 | 2.38232374 | 2.37760169 | 2.39646535 | +0.01886366 |

W is the sliding window; E is the range of relative-position bias. All six CPU fits trained from scratch for 108 updates, with matching batches within seed, and scored 1,411 argument targets (4,020 bytes) from held-out training repositories. Both workers passed the compact-extent output/gradient checks. Deltas reported by workers are computed before display rounding.

W12/E12 beat both controls at 83 and neither at 149 (2/4, required 4/4). The earlier 4/4 on a different panel does not rescue confirmation. W24/E12 beat stock twice here but split in discovery; it is not the preregistered candidate. Do not promote a shorter window for equal-update quality. This does not overturn the observed official matched-wall gain or establish its cause.
