Vary replay of pre- and post-attention sublayers; keep attention outside checkpointing.
No GPU submission for this branch; latest accepted sr-53 job is the separate projection diagnostic 0.
CPU pre-all + post-first saved 10.94 MiB and 10.66% replay GEMM FLOPs vs two whole blocks.
40 vs 20 replay GEMMs: equal CPU outputs and lower FLOPs do not establish H100 speed or HBM fit.
Next: compare both placements on identical native peak-stage batches before integrating.
