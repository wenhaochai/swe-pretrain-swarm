# Candidate-length correction replicates on the second TRAIN panel

Each seed used one scratch Inkling model trained for 108 updates. All three calibrators used the same 1,272 calibration targets; their frozen logits were scored on the same 1,411 held-out targets (4,020 argument bytes). Lower BPB is better.

| Seed | Inverse temperature | Temp only | True length (slope) | Shuffled length (slope) |
|---:|---:|---:|---:|---:|
| 83 | 0.84829087 | 2.40560342 | 2.39516892 (-0.36578545) | 2.40552920 (0.04951918) |
| 149 | 0.88116664 | 2.34558264 | 2.32972243 (-0.36618787) | 2.34500630 (0.06797833) |

Four new paired wins, meeting the preregistered replication criterion. Test gains vs temperature-only were 0.01043450 and 0.01586021 BPB. This confirms the narrow-model result on two panels, not official quality or scoring speed. Next: test a train-only, source-only production implementation for numerical parity, checkpoint reload, and scoring overhead before any official comparison. Do not change the queued macro-only job.
