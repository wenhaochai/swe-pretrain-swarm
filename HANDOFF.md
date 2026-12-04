Hypothesis: resolved-only cooldown (res0_rel 0 after phase2_frac; phase 1 = reference plan, phase 2 resumes the phase-1 cursor) lowers dev tool-arg BPB; dose check with phase2_frac 0.85, so resolved-only applies only in the late decay tail; next 15m screen if p70 is neutral or negative.
Code: sr-69/data-v2-res1-cooldown15-p85/ (= /workspace/v2exp16, packed /workspace/v2exp16.tar.gz sha 01329442); differs from sr-69/data-v2-res1-cooldown15 only in the defaults noted above.
Queue: not submitted yet (one slot; job 4 = cooldown15 queued 2026-12-04 04:21 UTC; control job 3 = 0.22175).
Check: passes preflight.py --static; phase-switch code identical to cooldown15.
Builds-on: sr-69/data-v2-res1-cooldown15@e6bee1958, sr-69/data-v2-ctrl15
