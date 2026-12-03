# Initialization factorial: retain stock

Eight scratch fits at 108 updates. Each arm scored 1,411 targets (4,020 argument bytes) on the same held-out `/data/train` repository panel. Lower BPB is better.

| Seed | Stock | Independent head | Larger embeddings | Both | Mean head effect | Mean scale effect | Interaction |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 83 | 2.47514449 | 2.46362892 | 2.45979685 | 2.47949320 | 0.00409039 | 0.00025832 | 0.03121192 |
| 149 | 2.38232374 | 2.42550633 | 2.38932920 | 2.40030723 | 0.02708031 | -0.00909682 | -0.03220456 |

Effects are BPB differences, averaged over the other factor. Interaction = both − head − scale + stock.
The combination lost to stock twice and won only against head-only at seed 149: 1/6 required comparisons. The interaction changed sign. Neither single change beat stock twice. Do not promote any initialization change from this screen; this does not evaluate the full nanotb/439 recipe.
