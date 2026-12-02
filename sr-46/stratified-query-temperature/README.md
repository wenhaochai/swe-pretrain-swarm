# Stratified query temperature (Group A, issue #889794d)

Builds-on: sr-12/exp04-a15m-qwen3-winner@3667f62b. Hypothesis: query heads which share a KV projection benefit from different initial attention sharpness. Multiply post-RoPE Q by `exp(clamp(log_scale, -log(4), log(4)))` for each query head. Within each KV group the initial scales span `1/sqrt(2)` to `sqrt(2)` uniformly in log space. A single query per group initializes to one. Extra learned FP32 parameters: 16 per block, 384 at default size. No additional attention pass. No pointer, adaptation, or data change. Inspired by Henry et al., Query-Key Normalization for Transformers (2020).

`test_headtemp.py BASE ARM`: same-seed shared weights match bitwise; forcing unit scale recovers exact parent outputs on packed CPU inputs; every head scale has nonzero finite gradient. `production_pair.sh BASE ARM DATA OUT`: 256-step reduced Muon trainer. `score_batch.py BASE ARM PANEL OUT SEED`: matched argument targets from held TRAIN repos; not dev. Do not include pilot data, checkpoints, tests, etc. in a submission archive. Only pack recipe/ after the distributed trainer preflight.

Two seeds: control → arm 3.45608 → 3.45360 (16/32 repo wins), 3.54591 → 3.60087 (11/32). No replicated gain: shelve. Both CPU checkpoints passed live judge decode_offsets, causal and variable-length stateless probes (max diff zero).
