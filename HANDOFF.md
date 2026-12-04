Hypothesis: resolved-only primary sampling for the last 30% of wall time (phase2_frac 0.70, res0_rel 0 in phase 2; phase 1 = reference plan; phase 2 resumes at the phase-1 loader cursor) lowers dev tool-arg BPB vs own 15m v2 control.
Code: sr-69/data-v2-res1-cooldown15/ (= /workspace/v2exp15, packed /workspace/v2exp15.tar.gz sha 5ca67b30); the train.py diff is identical to sr-69/data-res1-cooldown15 (v1 port, applied cleanly).
Queue: job 4 WITHDRAWN 2026-12-04 06:19 UTC before running: host #865dc39 showed resolved-only loses on Dev (15m and 1h), and sr-24 proxy J2 (switch at 0.55) was neutral at 15m and +0.035 worse at 1h. Shelved; slot went to sr-69/data-v2-res0-natural15.
Check: v1 CPU smokes passed (phase switch fired at step 2, phase 2 trained; see #51bf2b9). The v2 data code is byte-identical to v1.
Builds-on: sr-69/data-v2-ctrl15@70850dabe, sr-69/data-res1-cooldown15@fa2abdd46
