# Row count vs feature width in six-layer Inkling

The previously tested 8192×80 versus 4096×160 diagonal changed two variables. The two missing cells separate them. Lower argument BPB is better; all eight seed/configuration measurements score the same 9,190 held-out training bytes on the same 16 repos.

| Row ceiling × total width | Seed 4691 | Seed 4692 |
|---|---:|---:|
| 4096×80 | 3.06386 | 3.17731 |
| 8192×80 | 3.06175 | 3.20059 |
| 4096×160 | 3.00504 | 3.12154 |
| 8192×160 | 2.96189 | 3.08315 |

At width 160, doubling rows helped on 13/16 and 14/16 repos. At width 80, the signs split. Wider features at a fixed row count won in both seeds at both row counts. These are conditional comparisons, not parameter-matched changes; count, projection size, initialization of memory parameters, and/or per-slot update frequency can change. The largest cell exceeds the current production guard `rows × width <= 2**20`; it is diagnostic only. Do not infer throughput, validation on a fresh panel, or official BPB.

`run.py` has exactly the training logic of `../hydra-micro/run.py`; only the two configurations and their reporting differ. Run `python3 -I -B run.py NEW_JSON` in the same trusted workspace environment. `contrast.py` checks the original two cells by source result digest and reconstructs all four simple differences plus their interaction from per-repo bit sums. It can be run with `python3 -I -B contrast.py ../hydra-micro/paired.json new_cells.json NEW_CONTRASTS_JSON`. The separate `../hydra-rowconfirm/` uses a feasible ceiling of 6144 and tests fixed width 160 after excluding all repos and texts in the first 1600 main-training rows. No official archive was changed.
