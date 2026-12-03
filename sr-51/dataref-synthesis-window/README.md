# Novelty weighting for two-window data selection (CPU development)
Builds-on: sr-51/dataref-third-replication@755988b78; two-window port sr-51/dataref-v1-window15@60c2e288e.

Issue c85d91f. Reference tags cat6 and cat7 identify argument tokens by earlier bigram occurrence, not semantic novelty. Compare 2*cat6 + cat7 against cat6 + cat7 only in the choice between the stock and opposite windows. Keep tie, warmup and EOS behavior; no change to objective, length, sessions, network or scoring. This is a heuristic to focus spending on less predictable text, not an unbiased sampler. An unweighted selection may win by retaining more useful context or more total argument targets.

Preregistered: original 96-session TRAIN fit and 48 disjoint repositories; two new from-scratch fits, seeds 8/9, D64, T256/B2, 128 updates each. Reuse verified raw-count checkpoints only for scoring and require reproduction of both original baseline vectors. Estimate paired pooled held-TRAIN argument BPB, joint repository bootstrap conditional on panel/seeds. Both deltas must be negative to justify disjoint-panel replication. Not an official recipe, no archive or dispatch.
