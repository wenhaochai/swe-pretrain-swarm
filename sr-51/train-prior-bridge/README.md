# Separate the all-token training prior from the tool-argument scoring prior

Builds-on: sr-51/args-affinity-order-384@76f8bfae9 (original order controls). When all-token CE and argument-only evaluation see different target distributions, the model may learn to cancel part of its argument prior. Change the fixed logits bias during optimization to log q; retain the original log p at evaluation. p is the args8 TRAIN marginal. q_i = (count_i + V p_i)/(N+V), with counts over all 48,768 prediction targets in this seed's original 384 windows. The V pseudocounts shrink the small sample toward the argument prior. No label weighting, reordering, extra rows, scorer changes, or bigram features. Under label shift this factors a marginal correction out of the learned logits; label shift itself is not assumed to hold.

Preregistered CPU decision: train seeds 2 and 3 anew; compare to pinned numeric controls (not checkpoints). Require both pooled held-TRAIN argument BPB deltas <0, then independent-panel replication, not immediate GPU promotion. Same 48 repositories as previous studies. Report negative results too. The timed official trainer has role weights, unlike this proxy, so any later port needs counts weighted by the actual loss. Reproduce: `python -IB bridge.py CONTROL_ROOT NEW_OUT SEED`.

## Matched result: passes the two-seed screen

| Seed | Control BPB | Separate priors BPB | Difference | Repos improved |
|---|---:|---:|---:|---:|
| 2 | 3.719279 | 3.694172 | −0.025107 | 28/48 |
| 3 | 3.698307 | 3.679718 | −0.018589 | 35/48 |

Mean paired change −0.021848 held-TRAIN argument BPB. Descriptive 95% interval [−0.041569, −0.001537] from 10,000 paired repository resamples (RNG 52), conditional on these two fits and this reused panel. Each run verified 1,536 training-chunk corrections and 1,312 unchanged evaluation calls. Next decision requires independent held-TRAIN repositories; no dev result, scorer change, or H100 promotion.
