Hypothesis: per-channel attention/FFN gains initialized at 2.0/0.5 improve the one-pass 12-layer Inkling parent without a matrix multiplication.
Last submission: separate 24-layer job 0, verified running at 06:33 UTC on Dec 3. This 12-layer candidate has no launch receipt.
Expected comparison: lower ranked dev_bpb_tool_args than nanotb/364 (0.14900468, 3495.39 s, 4578 steps); score not yet measured.
Next: run python3 -I /workspace/sr50-checks/gain_slot_tick.py; it polls job 0, verifies the digest and submits once. Never resubmit if an intent exists.
Matched train-only CPU studies: 4/4 gains wins at T96 (mean −0.014453, 0f03989) and T384 (−0.020596, c3e135c). Same argument targets; unequal context-loss exposure and compute.
