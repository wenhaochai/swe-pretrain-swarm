# Equal-head distance control

Fix the first two tables to current-only. Keep both other tables' normal **third hash coordinate** live, and put either the previous byte or the two-back byte there. The middle coordinate stays the same missing-history sentinel in all four tables and both arms. This matches the number of history-sensitive tables, allocation, hash coefficients, optimizer and batches; it does not equalize input distributions, row utilization or collisions.

| Seed | Previous byte | Two-back byte | Δ argument BPB | Previous wins |
|---|---:|---:|---:|---:|
| 46111 | 3.266127 | 3.298374 | −0.032247 | 12/16 |
| 46112 | 3.172298 | 3.186172 | −0.013874 | 9/16 |

Both seeds favor nearer history, by less than the unequal-head comparison. The farther arm exactly replays both trained far cells from `../hydra-selectlag` including every repo's bit sum and all visited row counts. On the two lag-sensitive tables the previous-byte arm visited *fewer* rows (516/506 vs 614/605 and 531/525 vs 633/625). Using fewer rows did not prevent better BPB on this panel. This is not proof that other lags cannot add complementary information. Keep the official job-5 architecture unchanged.

Run as for `../hydra-selectlag`. `python3 -IB run.py NEW_JSON`; `python3 -IB check.py result.json ../hydra-selectlag/result.json ../inkling-stage5-screen/screen.py`. Tests scalar row IDs at pack boundaries and both distances, exact trained far replay, and paired repo deltas. No scoring weights or fitted tables shipped.
