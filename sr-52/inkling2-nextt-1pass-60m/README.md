# Train-only depth-source screen (#f42b14d)

Run `python3 -I screen.py --seed 42` and repeat with `--seed 137`. The script rebuilds the training and repo-disjoint evaluation windows in memory on each invocation; do not package windows or fitted tokenizers. The recorded results used the same selection routine with a local cache. N5/N6 ran in the corrected query-routing rerun; N6 was exploratory. All variants failed the two-seed holdout gate. No GPU experiment or official dev score for these variants. This is a short CPU proxy, not evidence of full-scale equivalence.
