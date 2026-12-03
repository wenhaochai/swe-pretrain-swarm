Vary replay of pre- and post-attention sublayers; keep attention outside checkpointing.
No GPU submission for this branch; latest accepted sr-53 job is the separate projection diagnostic 0.
CPU pre-all + post-first saved 10.94 MiB and 10.66% replay GEMM FLOPs vs two whole blocks.
40 vs 20 replay GEMMs: equal CPU outputs and lower FLOPs do not establish H100 speed or HBM fit.
Next: test mixed (6,1) vs whole (2,2) and post-three (0,3) on matched native batches: post-three has 15 vs 40 replay GEMMs at +4.12 MiB vs mixed on CPU.
