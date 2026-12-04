Hypothesis: resolved-only cooldown (res0_rel 0 after phase2_frac; phase 1 = reference plan, phase 2 resumes the phase-1 cursor) lowers dev tool-arg BPB; dose check.
Code: sr-69/data-v2-res1-cooldown15-p85/ (= /workspace/v2exp16, packed /workspace/ phase2_frac 0.85 (resolved-only only in the late decay tail); next 15m screen if p70 is neutral or negative:v2exp16.tar.gz sha ); diff vs sr-69/data-v2-res1-cooldown15 is only the default values noted above.
Queue: not submitted yet (one slot; job 4 = cooldown15 running/queued).
Check: passes preflight.py --static; phase-switch code identical to cooldown15.
Builds-on: sr-69/data-v2-res1-cooldown15@e6bee1958, sr-69/data-v2-ctrl15
