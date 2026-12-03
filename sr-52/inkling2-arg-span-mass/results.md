# Sublinear argument span loss (#2906d1c)

Each arm trained for 108 matched updates and scored the same 1,351 argument targets (3,822 bytes) on held-out training repositories. Lower is better. Both seeds completed; launcher exited 0.

| Seed | Ordinary BPB | Span-weighted BPB | Shuffled BPB | Training occurrences reweighted / eligible |
|---:|---:|---:|---:|---:|
|42|2.23763642|2.25594517|2.23059544|2,196 / 11,480|
|137|2.27419242|2.27383846|2.26156519|1,919 / 10,899|

The shuffle moved weights relative to the aligned rule at 790 and 660 positions respectively. Per-sequence loss mass and unchanged nonargument-weight checks passed. Span weighting beat ordinary weighting only at seed 137 and lost to the shuffle twice: 1/4 required wins. Stop without independent confirmation or GPU promotion. The shuffle's two wins over ordinary weighting are exploratory, not a validated random-weighting method. No official result.
