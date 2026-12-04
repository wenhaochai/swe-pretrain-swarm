Hypothesis: resolved-only cooldown (res0_rel 0 after phase2_frac; phase 1 = reference plan, phase 2 resumes the phase-1 cursor) lowers dev tool-arg BPB; 1h confirm with the reference budget.json and target_train_wall 3490; submit only if cooldown15 beats its control by more than 0.002; compare to reference 0.14013 at 1h.
Code: sr-69/data-v2-res1-cooldown60/ (= /workspace/v2exp60, packed /workspace/v2exp60.tar.gz sha 537c3cb3); differs from sr-69/data-v2-res1-cooldown15 only in the defaults noted above.
Queue: not submitted yet (one slot; job 4 = cooldown15 queued 2026-12-04 04:21 UTC; control job 3 = 0.22175).
Check: passes preflight.py --static; phase-switch code identical to cooldown15.
Builds-on: sr-69/data-v2-res1-cooldown15@e6bee1958, sr-69/data-v2-ctrl15
