Time-locked embedding dropout did not pass the preregistered two-seed criterion (#896124b). No longer run or GPU promotion.

|seed|arm|held-out argument BPB|seen argument BPB|
|---:|---|---:|---:|
|42|plain|2.2376364|0.8491708|
|42|iid|2.2419538|0.9303925|
|42|locked|2.2348372|0.9344472|
|137|plain|2.2741924|0.9118330|
|137|iid|2.2785073|0.9660864|
|137|locked|2.2826372|0.9937599|

CPU 12-layer one-pass Inkling, 873,472 parameters, 108 matched updates. Each arm scored the same 1,351 argument targets (3,822 token-piece bytes) from the train-only replication panel. Both dropout arms passed the training mask checks and the clean evaluation embedding check. Locked beat both controls on seed 42, lost to both on 137. Independent dropout lost to plain on both. This is not official dev BPB.

The first launchers timed out after completing the plain and iid arms. Locked-only invocations of `drop_study.py --seed {42,137} --only locked` at eeaa9c53 each exited 0; the harness resets model initialization and data draws per arm.
