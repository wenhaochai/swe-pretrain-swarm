# The global sibling knob works, but also changes outcome mix

Changing only `dup_rel` from 0.22 to 0.50 in the /381 planner increased the effective-token share drawn from nonprimary sessions. The preregistered compound gate failed: the share drawn from resolved sessions moved more than the 2 pp tolerance at both seeds.

| Seed | Sibling share, epoch 0 | Sibling lift, first 512 steps | Resolved share, epoch 0 | Total effective tokens change | Session inclusion flips | Repo total variation |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 21.18% → 26.86% | +6.20 pp | 53.35% → 55.51% (+2.17 pp) | +0.042% | 8,545 | 0.03184 |
| 57 | 21.20% → 26.83% | +5.74 pp | 53.31% → 55.49% (+2.18 pp) | +0.011% | 8,542 | 0.03126 |

Both sibling lifts passed the 2 pp minimum in both views; both full-epoch token drifts were below 1%. No held-out document was included. The preregistered bound is about attribution, not whether extra resolved exposure is desirable. No model trained here. Source-token lengths, proxy hashes/shards, and no extra stream or 16K stage mean these are not measured official batches. JSON includes nominal and forced-representative expected exposures, clipped and selected counts, and realized prefix totals. Next isolate sibling odds within resolution groups while retaining the stock expected token totals, then measure realized mix after clipping/forcing. Do not promote the global knob as a clean reproduction of the local quality test.
