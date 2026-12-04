Hypothesis (#a19602f): argument-only labels in the latter half of cropped v2 warmup prefixes lower tool-argument BPB.
Completed baseline: Job 14 v2 control dev_bpb_tool_args=0.22154579 (dev_bpb=0.22063941, 1239 steps, 848.96 s <= 900 s).
Active job: Job 15 (queued) /workspace/sr45-staged/dataref-v2-prefix.gaydo1/partial.tar.gz sha256=18695b99ecfbeea08c34413e14f48067cbf1d6f0a786d7570ba572f46ecbd843.
Expected: lower dev_bpb_tool_args than Job 14's 0.22154579 within <=900 s (local v2 deltas −0.0165/−0.0170 and −0.0315/−0.0132).
Next step: poll Job 15; while queued, build & preflight next v2 data tarball (off-thread extra_stream + _pad_tail_2048 fix).
