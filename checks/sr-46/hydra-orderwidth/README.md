# Is an even width split best across the four hash tables?

At 4096 rows and total width 160 on the original micro panel (16 held-out training repos, 9,190 argument bytes), both prespecified uneven allocations beat the archived equal split in both seeds. Widths are ordered bigram, bigram, trigram, trigram.

| Widths | Seed 4691 | Seed 4692 | Repos beating equal, by seed |
|---|---:|---:|---:|
| 40/40/40/40 | 3.00504 | 3.12154 | — |
| 60/60/20/20 | 2.96889 | 3.11870 | 12/16, 10/16 |
| 20/20/60/60 | 2.96667 | 3.09484 | 13/16, 12/16 |

Pooled argument BPB = total masked next-byte negative log probability in bits divided by argument bytes. All arms use the same batch schedule, embedding normalization, and projection. Embedding parameter counts differ by ±640 vs equal because the four table sizes are different primes; reallocating channels also changes the random table samples. Trigram-heavy had the best point estimate, but this is one repeatedly evaluated panel, not official BPB. No change to an official archive.

Reproduce in the original trusted workspace layout with `plan.json` adjacent to `run.py`, `hydra-micro46/{paired.json,run.py}` as pinned in the plan and the Stage-5 dependencies of the sibling `hydra-micro` experiment. Pin to an available single CPU other than 32 and run `python3 -I -B run.py NEW_JSON`. `aggregate.json` records the raw per-repo bit sums, byte denominators, parameter counts, initial-output and trained causal checks.
