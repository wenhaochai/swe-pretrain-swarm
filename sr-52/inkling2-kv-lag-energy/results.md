# Sliding K/V lag-energy screen (#03e4f9e)

Each arm trained for 108 updates and scored the same held-out training-repository panel (1,351 argument target occurrences, 3,822 piece bytes). Lower BPB is better. Both launchers exited 0.

| Seed | Plain | Near-first | Far-first |
|---:|---:|---:|---:|
|42|2.23763642|2.25396598|2.23183616|
|137|2.27419242|2.28355115|2.27654382|

Per-channel norm checks passed. Near-first assigned 61.8% / 60.2% of delayed-tap energy to lag one (vs 34.0% / 32.5% for plain). Despite this verified shift, near-first lost to plain and far-first at both seeds. Far-first split vs plain. Stop without confirmation or GPU promotion. This is initialization on a T96, D64 proxy, not an ablation of learned short convolution and not an official score.
