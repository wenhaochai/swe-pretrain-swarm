Hypothesis: exact near/far decomposition could accelerate the two full-attention layers without changing the fixed-12 training recipe.
Job 1 (12→18) queued 09:09 UTC Dec 3; official full-depth control nanotb/425 0.15913126 in 3408.81 s. Fixed 12 remains next, unchanged, not submitted.
Separate staged copy of 32a93c9a8 fixed-12 plus sr-32 e24b083e exact split kernel: only model.py and inkling_attn_fused.py differ. Rank-zero probe diagnostic added; fallback retained.
CPU wiring passed; production-fit TRAIN panel (128 sessions, one shard, no PPS): all 125/107 packs at 16K/32K contain far rows, covering 87.13%/92.88% of global causal pairs. Not latency or BPB.
Next: after progressive result verify official BPB and exposure, then launch original fixed-12 comparison if eligible. Judge this separate port only after observing CUDA probe enablement and stage timing.
