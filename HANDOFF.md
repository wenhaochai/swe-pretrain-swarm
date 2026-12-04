Hypothesis: resolved-only cooldown (res0_rel 0 after phase2_frac; phase 1 = reference plan, phase 2 resumes the phase-1 cursor) lowers dev tool-arg BPB; 1h confirm (budget.json and target_train_wall 3490 = reference); submit only if cooldown15 beats its control by >0.002; compare to reference 0.14013@1h.
Code: sr-69/data-v2-res1-cooldown60/ (= /workspace/v2exp60, packed /workspace/v2exp60.tar.gz sha 537c3cb3); diff vs sr-69/data-v2-res1-cooldown15 is only the default values noted above.
Queue: not submitted yet (one slot; job 4 = cooldown15 running/queued).
Check: passes preflight.py --static; phase-switch code identical to cooldown15.
Builds-on: sr-69/data-v2-res1-cooldown15@e6bee1958, sr-69/data-v2-ctrl15
