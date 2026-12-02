# Sharper initial global attention at T1024→2048 (b50893f)

The treatment sets the global block's trainable Q RMS weight to 1.5 at initialization instead of 1. No added parameters, operations or inference calibration. Verified exact seeded state parity except `layers.5.q_norm`; all K and local Q unchanged. Runtime tokenizer bytes matched. The global Q weight RMS ended at 0.9560 (control) and 1.4197 (treatment); the optimizer did not erase the scale difference.

Native CPU comparison, from scratch: 32 fit TRAIN sessions (512:544), 128 equal steps, 262,144 positions, 58 updates at T1024 then 70 at T2048. The scorer used 2K windows and all 175,118 argument bytes on 12 held TRAIN sessions, with distinct repository keys excluded from these 32 fit sessions. Some held keys recur in earlier studies. The older 512-context screens are not a matched comparison to this one.

| BPB | Initial Q=1 | Initial Q=1.5 |
|---|---:|---:|
| All arguments, initialized | 5.112775 | 5.112840 |
| All arguments, trained | 3.095941 | 3.105848 |
| First four calls, trained | 2.180963 | 2.177461 |
| Remaining calls, trained | 3.124625 | 3.134952 |

Treatment minus control +0.009906 BPB, 6/12 sessions better. Paired-session bootstrap 95% interval [−0.001686,+0.028646] conditional on these fits. Dropping any one session gives a difference between +0.002658 and +0.011063; the aggregate does not hinge on one repository. Neither preregistered threshold (≥0.01 improvement, ≥8 wins) passed. Keep standard Q initialization. No 32K Dev or GPU throughput conclusion.
