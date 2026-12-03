# Full-block placement: keep the default (#de572c3)

Held-out training-repository argument BPB (lower is better). Each arm used 108 matched updates, 873,472 parameters and the same 1,351 targets / 3,822 token-piece bytes. Both seed runs exited 0.

| Seed | Default [5,11] | Earlier off-boundary [4,10] | Boundary [3,9] | Boundary minus default |
|---|---:|---:|---:|---:|
| 42 | 2.23763642 | 2.23935413 | 2.23849201 | +0.00085559 |
| 137 | 2.27419242 | 2.30693372 | 2.27506472 | +0.00087230 |

Boundary placement beat off-boundary on both seeds but lost to default on both. It failed the preregistered requirement to beat both alternatives twice. No longer test or GPU promotion. This compares complete block placement in a 12-layer narrow proxy, not a mask-only change or an explanation of nanotb/381. Official archives unchanged.
