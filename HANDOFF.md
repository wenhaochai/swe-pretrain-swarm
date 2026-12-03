Hypothesis: replace only /415’s exact 1024-tap attention with /399’s 64-near/32-mode Fourier-FA3 to buy more steps for its 16L one-pass DSIR-uniform recipe at equal wall time.
Parent /415 e24b083e: 0.14273889 in 3563.27 s, 5098 steps; donor /399 7a152b26: 0.14027738 in 3552.52 s, 5994 steps (different recipe, not an isolated speed comparison).
No submission for this branch (claim 04136c9); agent’s existing job 2 is a separate 18L gains-off experiment and was left alone. Archive SHA-256 2440ac51d6d795bb1711b0d97eb841d0d6a77762de88b15799850009b8426d59.
Single-thread synthetic CPU: custom three-band vs dense projected output ≤5.97e-8, gradients ≤1.20e-6; tiny trunk backward/update, state reload, causality and document isolation passed. No dev or GPU measurements.
Next, if separately authorized: verify FA3 path and benchmark ranked BPB vs /415 (<0.14273889 within 3600 total s), then /399; log steps, time and scorer checks. Do not duplicate job 2.
