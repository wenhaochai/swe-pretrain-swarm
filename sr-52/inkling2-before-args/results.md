# Context loss immediately before argument spans (#b3fc35f)

Each arm trained for 108 matched updates and scored the same 1,351 argument targets (3,822 bytes) on the held-out training-repository panel. Lower BPB is better. Both seed runs completed; the launcher exited 0.

| Seed | Ordinary | Immediately before arguments | Shuffled within sequence and role |
|---:|---:|---:|---:|
|42|2.23763642|2.25831982|2.23683597|
|137|2.27419242|2.28051790|2.25871045|

The targeted rule flagged 402 and 411 pre-argument occurrences respectively across the draws. Sequence-mass and unchanged argument-weight assertions passed. Targeting the transitions lost to both controls at both seeds: 0/4 required wins. Stop without confirmation or GPU promotion. The shuffled control outperforming ordinary weighting is exploratory, not a reason to adopt it.
