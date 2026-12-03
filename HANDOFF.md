Hypothesis #62b3b77: stage-aware checkpointing needs distinct preflight shapes and coordinated rank fallback.
Last official: job 1 macro-only queued; control job 0 reached 0.1651024988 in 3533.30s.
Expected official result: matched tokenizer-only comparison; direction unknown. Do not duplicate job 1.
CPU passed: both ranks visited three shapes normally, stopped together on injected second-shape OOM, and preserved Torch RNG in both cases.
No measured H100 allocation, runtime, optimizer workspace headroom or dev score for this branch.
