# Shuffled-lag replication (#80741a8): no promotion

Both CPU seeds completed 108 updates per arm and exited 0. Each arm scored the same 1,411 held-out training argument targets (4,020 piece bytes) on a different repository panel from discovery. Lower BPB is better.

| Model seed | Plain BPB | Shuffle 5217 BPB | Shuffle 5218 BPB |
|---:|---:|---:|---:|
| 73 | 2.40011059 | 2.39321169 | 2.38853511 |
| 101 | 2.46226498 | 2.46389317 | 2.43986152 |

The alternate ordering (5218) beat plain on both seeds. The discovery ordering (5217) beat plain only on 73. The preregistered requirement was that both orderings win on both seeds, so do not select an ordering post hoc or promote this to the GPU. Neither official archive changed.
