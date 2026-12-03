# Frozen two-window selector: larger-fit CPU replication
Builds-on: sr-51/two-window-args@266acd493

Before fitting: first 96 TRAIN sessions vs 24 in discovery, first 96 contiguous token ranges, preserve metadata, assert no repository overlap with the same pinned 48 singleton held-TRAIN repositories. Four internal holdout docs. Fresh fits from scratch, seeds 4 and 5, stock and selection each. Double steps to 256 (131072 training tokens); keep the D48 T256 args8 architecture, BPE settings, optimizer, MTP and scorer. Candidate trainer and pick.py must reproduce discovery source hashes. No tuning. No prior controls or weights reused. The harness calls the treatment directory `bridge` for compatibility only.

Metric: same judge-span, half-overlap, seed-527 up-to-32-targets-per-repository estimated pooled argument BPB. Verify matched within-seed tokenizer and inference marginal before scoring. Pass only if both seed deltas (selection minus stock) are strictly negative. Report joint 10000-draw paired-repository interval conditional on these seeds/panel, and publish failures. Separate future question: realistic planner overhead and consumed alternate-window exposure at production context. Do not extrapolate CPU BPB to dev.

Run `python -IB replicate.py prepare OUT /tmp/sr51-bridge-independent/panel.json`; for each seed `train OUT SEED control`, `train OUT SEED bridge`, `pair OUT SEED`; finally `report OUT`. All derived artifacts scratch-only. Not an official submission.

## Result: passed on the larger TRAIN fit

Seed 4: 3.787658 → 3.594468 (−0.193190), 42/48 repositories improved. Seed 5: 3.694760 → 3.646661 (−0.048100), 33/48 improved. Mean paired delta −0.120645 BPB; 95% paired-repository interval [−0.154238, −0.090477], conditional on this panel and seeds. Each seed sampled 1,536 targets representing 1,013,743 argument bytes. All four fits completed 256 updates, and within-seed tokenizer/prior checks passed. Changed logged epoch-zero long-window plans: 14/82 and 12/78, respectively; not consumed-window counts. Both signs passed the gate, but the gains differ appreciably by seed. Next: production-length overhead and consumed exposure, not a dev-quality claim or an immediate GPU promotion.
