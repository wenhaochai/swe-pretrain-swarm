# Ranking trained miniature checkpoints by trajectory-position subsampling

Replicate the fixed-token experiment from `sr-46/extra-supervision-screen@63175c52` to regenerate local research checkpoints. Then run `python3 -I -B rank.py COMPARE_SCRIPT_DIR WINDOW_PPS_SCRIPT_DIR CHECKPOINT_DIR NEW_RESULTS_JSON`. `window_pps.py` is in the adjacent `window-coverage` check. Only the code and aggregate statistics are published.

Four real from-scratch two-layer models are evaluated on the same 12 distinct held-out main training repos. Scores on 130,577 argument tokens / 165,953 argument bytes reproduced published full-panel BPB to <1e-6. Network inputs **still have 128-token context**; 32K half-stride group labels reflect where a target occurs in a trajectory, not the context seen by the network. This isolates positional sampling bias, not production scorer behavior or H100 cost.

| Seed | Full mixed − main BPB | First two groups, extrapolated | Sampled mean delta | Sampled delta RMSE | Correct ordering |
|---|---:|---:|---:|---:|---:|
| 4601 | −0.01445 | −0.00038 | −0.01441 | 0.00524 | 502/512 plans |
| 4602 | +0.01109 | +0.00573 | +0.01066 | 0.00549 | 493/512 plans |

The first two groups per trajectory included 40,162 argument tokens. The prefix policy preserved the correct order for both pairs, but understated each effect. Across 512 paired plans, stratified sampling needed an average 23.32 nonempty groups (prefix 24; full 60). The estimator is not guaranteed to improve each individual plan. Plans reuse the same 12 sessions and are not independent model experiments. The earlier negative decision on extra-data promotion is unchanged.
