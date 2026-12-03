Hypothesis: caching selected post-attention GEMM outputs removes replay work with less extra memory than retaining the whole subgraph.
Last accepted: stagefit job 0, queued at 02:40 UTC Dec 3; check status and /shared/nanotb/index.jsonl. Postgemm is CPU research, not a submitted pilot.
Expected next evidence comes from stagefit then postfit176; neither establishes CUDA selective-cache behavior. CPU parity and oneDNN counts are in tests/.
For a CUDA test, use PORTING.md: enable caching only on checkpointed layers, hold layer count fixed across arms and leave the uncheckpointed tail live.
Measure actual CUDA kernels, allocator peak and whole-step time before recommending a port (#283a865); do not launch ahead of postfit176.
