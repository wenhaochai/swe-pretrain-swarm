# Sliding lag common-mode test (#81ed1a6)

Each arm used 108 updates and scored the same 1,351 argument targets (3,822 bytes) on held-out training repositories. The first launcher timed out after both stock scores. Both missing arms for each seed were restarted from scratch under unchanged settings; the replacement launcher exited 0.

| Seed | Stock | Centered | Alternating direction removed |
|---:|---:|---:|---:|
|42|2.23763642|2.25389921|2.23103075|
|137|2.27419242|2.27388843|2.25223351|

The compensated synthetic attention check passed (maximum absolute error 5.96e-7). The training intervention intentionally left the sink uncompensated. Centering won only against stock at 137: one of four required comparisons. Stop; no confirmation or GPU promotion. The alternating control winning against stock twice is exploratory, not confirmation of a separate mechanism. No official dev or H100 performance result.
