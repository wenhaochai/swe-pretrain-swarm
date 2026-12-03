Native crop exposure audit: halve the already-computed unsupervised prefix per packed segment, keeping inputs, placement, and tokenizer fixed; no extra-stream change or training.
96 uniformly sampled train sessions, two rotations, native /381 code. T16384: +237,568 valid targets (+9.34%), including 31,903 argument targets; T32768: +245,760 (+5.28%), including 28,070 argument targets.
All old valid roles and targets retained; EOS and final prediction invalid. Two/three-token auxiliary candidate sets also expand (pre-topk); a main-CE-only CPU study cannot measure those effects.
Descriptive counts, not unique examples or production sampler shares; not BPB, gradient or H100 evidence. Do not substitute a global ctx_warmup=4096: T16384 already caps the reference warmup at 4096.
Replay tests/sr-50/data-halfwarm-exposure/audit.py with the pinned panel tokenizer as its argument. Details in attempt.json and checked.json. No judge, no model fits, no submission archive.
