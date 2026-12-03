# Fresh-panel lag-period test (#854fcf4)

Each arm trained for 108 matched updates and scored the same 1,411 argument targets (4,020 bytes) from held-out training repositories. Both seed workers passed the projection checks and the launcher exited 0.

| Seed | Stock | Remove period two | Remove period four |
|---:|---:|---:|---:|
|83|2.47514449|2.45948353|2.44999663|
|149|2.38232374|2.40447725|2.35893275|

Period two beat stock only at seed 83 and lost to period four at both seeds: one of four required wins. Stop without GPU promotion. Period four's two wins over stock are exploratory: it was the negative control, not an independently confirmed candidate. No official score or H100 timing.
