# Checkpointed eager 6+6+6 control

Job 5 ran out of H100 memory during eager MLP warmup. At 32,768 local tokens, enable existing split activation checkpointing in all 18 layers; keep attention outputs and replay only pre/post stages. Architecture, batch curriculum, budget and scoring stay fixed. Not yet validated on H100. Historical control notes follow.

# Repair job 4 before testing a different residual grouping

The original 18-layer, one-pass 6+6+6 GPU control failed during warmup (206.38 s, no score): `_SLIDE_PRE` Inductor emitted `async_compile.cpp_pybinding` and its host build raised PermissionError. Do not retry that archive or attempt to change sandbox permissions. Use the trainer's existing eager+Triton mode by default on every rank. Direct CUDA kernels remain enabled. This also skips optimizer helper compilation and uses one instead of two first-stage warmup steps. Throughput and H100 memory are unknown. No CE, wall-clock or architecture changes are bundled here. A usable repaired control is required before comparing a 6+12 candidate with the same execution mode.

Archive re-opened and compared against job 4's digest-verified original manifest: identical 18 flat files except the single `--compile` default digit in train.py; budget 3600 seconds, TTA false. Local CPU parser/default dispatch and reduced-width 18-layer forward/backward passed. This does not verify H100 execution.

Job 5 scorer preflight (not a GPU result): verified every extracted payload file against the submitted archive and loaded a local D128, 18-layer, one-pass 6+6+6 trainer-smoke checkpoint with the official CPU scorer. On the first training session through its first complete assistant turn (1,010 tokens; 88 tool-argument bytes; window cap 256), roundtrip and offsets passed, all eight causal perturbations had maximum difference zero, and the non-skipped stateless check had maximum difference zero. No dev access, retraining, or artifacts added to the payload. This checks the load-to-score path, not 32K behavior, GPU throughput, or model quality.
