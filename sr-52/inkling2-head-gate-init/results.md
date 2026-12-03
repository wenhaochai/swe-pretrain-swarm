# Keep stock sliding gate initialization

Held-out `/data/train` argument BPB at 108 updates, with 1,351 targets and 3,822 bytes for every arm:

| Seed | Stock | Within-head repeated rows | Same rows mixed across heads |
|---:|---:|---:|---:|
| 42 | 2.23763642 | 2.24219458 | 2.24367110 |
| 137 | 2.27419242 | 2.27157731 | 2.27291175 |

The within-head treatment beat the placement control twice but split against stock: 3/4 wins, below the preregistered 4/4 criterion. Both fixture checks passed (matching row multiset, different placement, independently trainable rows). No official dev measurement or production change.
