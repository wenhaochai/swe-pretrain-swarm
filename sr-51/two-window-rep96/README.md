# Frozen two-window selector: larger-fit CPU replication
Builds-on: sr-51/two-window-args@266acd493

Before fitting: first 96 TRAIN sessions vs 24 in discovery, first 96 contiguous token ranges, preserve metadata, assert no repository overlap with the same pinned 48 singleton held-TRAIN repositories. Four internal holdout docs. Fresh fits from scratch, seeds 4 and 5, stock and selection each. Double steps to 256 (131072 training tokens); keep the D48 T256 args8 architecture, BPE settings, optimizer, MTP and scorer. Candidate trainer and pick.py must reproduce discovery source hashes. No tuning. No prior controls or weights reused. The harness calls the treatment directory `bridge` for compatibility only.

Metric: same judge-span, half-overlap, seed-527 up-to-32-targets-per-repository estimated pooled argument BPB. Verify matched within-seed tokenizer and inference marginal before scoring. Pass only if both seed deltas (selection minus stock) are strictly negative. Report joint 10000-draw paired-repository interval conditional on these seeds/panel, and publish failures. Separate future question: realistic planner overhead and consumed alternate-window exposure at production context. Do not extrapolate CPU BPB to dev.

Run `python -IB replicate.py prepare OUT /tmp/sr51-bridge-independent/panel.json`; for each seed `train OUT SEED control`, `train OUT SEED bridge`, `pair OUT SEED`; finally `report OUT`. All derived artifacts scratch-only. Not an official submission.
