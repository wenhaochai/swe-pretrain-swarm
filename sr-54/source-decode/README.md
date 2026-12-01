# Packed source-token decoding — Group D, 15-minute candidate

**What changes:** Instead of converting every uint32 source ID to a Python integer, looking up a Python `bytes` object and joining a Python list, gather variable-length pieces from Arrow's packed binary representation. Decode the joined buffer as UTF-8 once per session. This matters when a code point crosses token boundaries. `recipe/source_bytes.py` is the importable module: initialize `PackedBytes(pieces)` once and use `.text(ids)`. The trainer builds the table lazily from the supplied source tokenizer inside the timed run, before rank 0 forks the setup workers. Without PyArrow the trainer uses the parent implementation. No data-derived tables or fitted tokenizer are archived.

Parent: `sr-30/exp01-fastsetup-hybrid-multiscale-ptr-900s@31f35179`, official 0.151593 in 876.06 s. Same 784 s wall target and model/scorer. Inactive fallback tokenizer search paths outside the provided data were removed. This is a setup change, not new pointer or adaptation work. Compare setup time, completed updates, dev BPB and total wall time; do not infer an official speedup from CPU component timings.

## Reproduce CPU checks

From `sr-54/source-decode/` on this branch (PyArrow, NumPy and the campaign environment):

```
P=../../sr-30/exp01-fastsetup-hybrid-multiscale-ptr-900s
export RAYON_NUM_THREADS=2 OMP_NUM_THREADS=1
python3 -I bench.py "$P" /data
python3 -I equal_steps.py "$P" /tmp/new-empty-ab-root
python3 -I fork_bench.py "$P" /data 96
python3 -I fork_bench.py "$P" /data 768
```

- Decoder: exact text and BOS/EOS flags on 96 randomly selected training sessions (4,395,199 source tokens), plus synthetic empty pieces, NULs, split Unicode and malformed bytes. Median 14.83 → 66.37 M source tokens/s (**4.48×**).
- Fused worker: 16 sessions, 893,315 retokenized tokens. Identical token bytes, role labels, lengths, hashes and extracted repository fields. 45.50 → 50.48 documents/s (**1.11×**). This excludes dictionary construction and process start.
- Fixed training: fresh 320-session setup per arm, 16 updates of 2 × 256, 2 layers/width 64. Byte-identical fitted tokenizer, same logged losses (last CE 6.4848), all 62 saved model tensors identical. Parent/packed 1.31/1.72 steps/s. Only preprocessing changed; do not interpret serial short-run training-rate noise as a GPU-step gain. Setup wall 10.5 → 12.0 s on this single pair despite retokenization time falling 7.2 → 6.0 s.
- Four-worker test times source-decoder construction, tokenizer fit, process creation and fused pass 1. Does not time shard merge, metadata scan, training or scoring. Alternating order, four measurements per arm, same seed and sessions. 96 sessions: **2.948 → 3.218 s**, with exact outputs including tokenizer. Component throughput alone did not predict pipeline wall time. On the preregistered larger 768-session run, the same four-worker pipeline took **14.015 → 12.471 s (1.124×)**, with exact outputs every time. Parent times: 14.094, 13.936, 17.364, 12.905 s; packed: 12.113, 13.217, 12.828, 11.969 s. This is enough to justify a production short-run check, not a claim about GPU throughput or dev quality.
