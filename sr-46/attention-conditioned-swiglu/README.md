# Attention-conditioned SwiGLU residual (sr-46, Group A)

Issue #20f15b6. Parent: sr-12/exp04-a15m-qwen3-winner@3667f62b. Replace `x + attn + mlp` with `x + attn + 2*sigmoid(attn)*mlp`. No new parameters or attention pass; no inference adaptation. See Pérez et al., FiLM (2018), for feature-wise modulation.

Two reduced production-trainer CPU runs, 256 updates and 131072 slots each, compared to the saved same-seed controls. Same 32 held TRAIN repos, 3072 sampled argument targets from a population of 566872 argument bytes. These are not dev scores. Arm minus control: seed 0 -0.01710 (17/32 repos improved); seed 1 +0.02523 (10/32). Conditional bootstrap intervals are in the JSON files. Both arm checkpoints passed CPU tokenization roundtrip, finite logits, future-EOS prefix invariance and repeat-call checks on the reduced fixture.

Decision: shelve the standalone change; neither a consistent benefit nor evidence for a longer run. Recipe records what was tested; inherited distributed trainer has not been hardened for an official launch. No official job for this branch.
