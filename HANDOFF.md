Hypothesis: training labels use canonical bigram history across the session, but a witness can fall outside the actual model crop.
GPU: job 1 (12→18, one hour) queued 08:19 UTC Dec 3; full-depth job 0 scored 0.15913126 in 3408.81 s. No GPU submission on this audit branch.
Train only: 128 frozen sessions excluded from BPE fitting; actual rotation at 16K/32K in epochs 0/1; use actual tagger, require agreement for every argument token.
Completed: no earlier in-crop matching bigram for 7.94%/8.02% of category-7 targets at 16K vs 3.18%/3.05% at 32K (rotations 0/1). Whole-session category parity passed. No PPS weighting or quality claim.
Next: if testing weights, compare crop-local vs session-global labels at fixed draws; do not change job 1 or the matched fixed-12 candidate.
