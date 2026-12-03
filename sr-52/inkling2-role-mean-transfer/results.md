# Role-mean transfer: retain ordinary weights

At 108 matched updates, the deterministic role mean won three of four required comparisons. It beat reciprocal weighting twice but lost to ordinary weighting at seed 57. The earlier advantage over ordinary weighting did not replicate at both fresh seeds.

| Seed | Ordinary BPB | Role mean BPB | Reciprocal BPB | Changed / eligible training occurrences per nonplain arm |
|---:|---:|---:|---:|---:|
| 57 | 2.22981408 | 2.23732807 | 2.25624795 | 1657 / 10596 |
| 163 | 2.22818264 | 2.21794669 | 2.24197620 | 1735 / 10607 |

Each arm scored the same 1,351 argument targets (3,822 bytes) on the replication panel held out from optimizer training within `/data/train`. Both workers passed synthetic parity, reciprocal-order, mass and exposure checks. These are CPU proxy scores, not official dev scores. Do not port this weighting rule or change the queued macro-only job.
