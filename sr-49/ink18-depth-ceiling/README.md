# 12→18 active layers: block visits vs equal data

Train-only CPU proxy. Run `python -IB sr-49/ink18-depth-ceiling/run.py` from the worktree. Preregistered in #1fe8586; frozen runner 582d744f. Four paired repository folds (seeds 101/202/303/404), width 64, context 128, six windows per update. All models are scored at 18 layers. BPB is measured on held-out training repositories; lower is better.

| Schedule | Updates | Tokens | Block visits (global) | Equal-repo BPB | Byte-pooled BPB |
|---|---:|---:|---:|---:|---:|
| 18 throughout | 110 | 84,480 | 1,980 (330) | 2.175445 | 2.256508 |
| 12 for 36 updates, 18 for 86 | 122 | 93,696 | 1,980 (330) | 2.147263 | 2.226613 |
| 18 throughout | 122 | 93,696 | 2,196 (366) | 2.149708 | 2.228645 |

Metrics are means across seeds; byte pooling is within each seed. Against the matched-visit control the progressive arm wins all four folds (mean equal-repo delta −0.028182; byte-pooled −0.029895), passing the preregistered retention rule. Against 122 full updates on identical batches and the same learning-rate schedule, it wins two of four (mean deltas −0.002445 and −0.002032). The experiment supports spending fewer early block visits to see more tokens; it does not show consistent improvement at equal data. Matching block visits is not matching FLOPs or wall time. These are not H100 measurements or official dev scores.

The runner checked initialization, prefix/shared draws, panel identity, unchanged parked weights, finite gradients on reactivation, causality and scoring-call independence. The staged one-hour GPU trial uses the same physical layers but restores depth by shared wall time, not step count.
