# Combining narrow row offsets and depth-six Pass A

`compose.py` splices only the guarded Pass A body into the pinned row-offset-only source. Stock `/381` forward, 16 backward tiles, unchanged Pass B history loop. At aligned N32768/D1024, offline SM90 compilation of each of the 13 non-target variants reproduced the row-only SASS hash. For the two targeted single-query variants, results below give static non-NOP instruction count / registers:

| Depth-six partial | Stock | Row only | History only | Both |
|---|---:|---:|---:|---:|
| BF16 | 1115 / 86 | 1078 / 72 | 1064 / 72 | 1036 / 64 |
| FP32 | 1104 / 88 | 1076 / 72 | 1027 / 80 | 985 / 64 |

Neither combined build spilled. Forced wide specialization at depth six reproduced both history-only resource dictionaries including formatted SASS hashes. The combined path reduces both metrics further at the six targeted model calls; these counts do not imply a wall-time gain. On a native device, compare row-only against both at depth six before attributing extra speed to unrolling. This is not in the next tiles-only train.

`python -IB compose.py compile` rebuilds the combined arms; previously verified controls are read from `backward_resources.jsonl` and `guarded_results.json`. `python -IB compose.py interp /path/to/d-prod-ar-replay/check_parity.py` runs finite/exact output, inference forward and full VJP comparisons at N129/D33 on the two targeted partial types and the depth-five three-query fallback, both with the real address guard and with a forced wide branch. No judge score or native timings.
