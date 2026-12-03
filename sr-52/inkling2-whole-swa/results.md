# Whole-model averaging screen (#b707cb3)

Held-out training-repository argument BPB, lower is better. Identical 1,351 targets / 3,822 piece bytes per arm. Both seed processes exited 0; FP32 snapshot 108 matched the final synchronized parameters exactly.

| Seed | Final | Head average | Trunk average | Whole average |
|---:|---:|---:|---:|---:|
|42|2.23763642|2.24139161|2.23670863|2.24152489|
|137|2.27419242|2.27677326|2.27649321|2.28022766|

Whole-model averaging lost to final and head-only at both seeds. Against final its BPB rose 0.00388847 and 0.00603524. Trunk-only split. Stop this four-snapshot schedule without independent confirmation; these 108-update, T96 CPU results do not test other averaging schedules or production GPU behavior.
