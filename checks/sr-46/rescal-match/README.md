# Matched fit support and swapped checkpoints

Does the frozen model's own marginal matter, or did the earlier result come from fitting its corpus-prior control on a different sample? Keep both 96-step scratch checkpoints, the 360 fit windows, 192 check windows and frozen strength 0.5. The matched prior uses empirical P(id|arg) vs P(id) from the same 22,673 valid fit targets, including 9,785 argument tokens. The residual uses the same observed argument counts vs expected counts under the raw checkpoint at exactly those 9,785 positions. All classes have add-one smoothing. A swap uses the *other* checkpoint's residual, with the same observed counts and positions. These are constant biases applied to all positions, not an inference gate. No new training here.

| Readout | 4601 arg BPB | 4601 other bits/token | 4602 arg BPB | 4602 other bits/token |
|---|---:|---:|---:|---:|
| Raw | 4.16903 | 4.97611 | 4.17346 | 5.10545 |
| Full-corpus prior (previous) | 4.05203 | 5.34309 | 4.06326 | 5.48697 |
| Matched prior | 4.09706 | 5.15293 | 4.10920 | 5.29891 |
| Other checkpoint's residual | 4.06743 | 5.11581 | 4.07078 | 5.26799 |
| Own residual | 4.03701 | 5.09893 | 4.06193 | 5.23774 |

Within the original **same** six repo holdout, own residual beats the matched prior on both measures for both seeds. It also beats the swap; computing expected counts for the scoring checkpoint appears useful. The swap is a local diagnostic only; not proposed for official training. The matched prior also incurs less off-target cost than the old full-corpus prior: part of the earlier comparison was due to fit support, not just changing the estimator. Off-target bits still rise vs raw. This stratified sample is not a new replication or corpus representative, and neither model is production sized.

5,743 literal argument bytes and 7,466 other lexical targets (BOS/padding/context excluded). `python3 -IB check.py ../residual-calibration/results.json` verifies raw/full-prior/own replay within 1e-7 total bits, provenance, and recomputes all deltas. For a full rerun, follow `../residual-calibration/README.md` to provision the pinned local parents in `/workspace`, then copy this `run.py` to an empty directory and run `python3 -IB /absolute/path/to/run.py`. Only the local research runner reads from-scratch diagnostic checkpoint files; neither the weights nor fitted vectors are published or used as submission inputs.
