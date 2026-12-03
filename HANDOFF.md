Hypothesis tested: a token-conditioned diagonal correction to Inkling's final depth query improves argument-span BPB relative to a static query.
No GPU submission for this branch; last sr-50 GPU submission was the separate 24-layer job 0 (queued as of 2026-12-03 04:03 UTC).
Measured CPU result: 0/4 wins; mean conditional minus static +0.008046 BPB, against the preregistered requirement of four strict wins.
Expected GPU result was never tested: retain the static read, do not launch this candidate, and do not treat these proxy scores as dev scores.
See sr-50/inkling2-query-depthread/STUDY.md and issue 34f007e for results; the queued successor is the separate 12-layer gain-only branch.
