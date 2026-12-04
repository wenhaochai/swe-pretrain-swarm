Hypothesis: natural-mix primary selection (--res0_rel 0.16 -> 1.0; failed sessions no longer down-weighted) lowers Dev tool-arg BPB vs own 15m v2 control (job 3 = 0.22175); motivated by host #865dc39 (resolved-only loses to natural mix by 0.0072 @15m, 0.0026 @1h).
Code: sr-69/data-v2-res0-natural15/ (= /workspace/v2r0x15, packed /workspace/v2r0x15.tar.gz sha 64d65ec3); one-line diff vs sr-69/data-v2-ctrl15: train.py:190 res0_rel default 1.0.
Queue: job 5 DONE 2026-12-04 08:01 UTC. Result: 0.22456 tool_args (1239 steps, 846 s) vs control 0.22175 -> +0.0028 WORSE. Negative; not pursued (no 1h, no 0.5 dose).
Check: preflight.py --static PASS; res0_rel only enters compute_selection_plan (train.py:1689, uninvert_sampler=1 so it is a plain multiplier); extra stream (require_res1) unchanged.
Builds-on: sr-69/data-v2-ctrl15@8f33499ff
