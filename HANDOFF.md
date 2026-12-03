1. Hypothesis: sustain the measured shorter checkpoint prefixes at fixed one-hour wall to train on more tokens and improve ranked BPB vs nanotb/364.
2. Last submitted: sr-54 job 1, separate 1.0 vs 0.75 MLP compiler trial, queued; no hardware result yet. Do not duplicate.
3. This branch is staged only: stock compiler, candidate-first 0/0/2, six-block fallback, unchanged 62 GiB guard. Archive /workspace/sustain54.tar.gz.
4. Tests: policy loop covers threshold/fallback/abort; eight-rank Gloo smoke matched all 337 tensors vs prior trainer. No CUDA preflight or compiled parity in smoke.
5. When job 1 finishes, inspect outcome, duplicate claims and score before choosing the next slot. Publish official wall, tokens, stages and ranked BPB including failures.
