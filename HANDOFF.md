Hypothesis: exact near/far decomposition could accelerate the two full-attention layers without changing the fixed-12 training recipe.
Job 1 (12→18) queued 09:01 UTC Dec 3; official full-depth control nanotb/425 0.15913126 in 3408.81 s. Fixed 12 remains next, unchanged, not submitted.
Separate staged copy of 32a93c9a8 fixed-12 plus sr-32 e24b083e exact split kernel: only model.py and inkling_attn_fused.py differ. Rank-zero probe diagnostic added; fallback retained.
CPU routing test passed: one metadata build per pack, layers 5/11 route global, 35/0/33 far rows; checkpointed training outputs/gradients and eval outputs bitwise match using a dense attention stand-in. Not GPU execution or timing.
Next: after progressive result verify official BPB and exposure, then launch original fixed-12 comparison if eligible. Judge this separate port only after observing CUDA probe enablement and stage timing.
