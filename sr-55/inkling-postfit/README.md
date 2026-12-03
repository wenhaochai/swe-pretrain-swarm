# Selective post-attention saves in one-pass Inkling

This is an 8×H100 throughput pilot for the **largest** training shape from `nanotb/364`: 32,768 tokens per window, two windows per GPU, 524,288 tokens per update. `sr-55/inkling-stagefit` tests only the smaller stages, where *all* core activations might fit. It does not test this policy. Architecture and data pipeline unchanged from the parent. No copy module or test-time adaptation.

Run 160 updates on a single fixed shape. Standard split checkpoint replays both `_block_pre` and `_block_post` for six core layers. This candidate replays `_block_pre` exactly as before, but preserves the post subgraph (including the MLP). At startup, trial six retained layers; if the max measured allocation across ranks exceeds 62 GiB or any rank runs out of memory, repeat with the first three; otherwise retain none. Peak measurement excludes live optimizer and training auxiliary state, which is why the parent's reserve is preserved. Training and scoring time include all probes. This is not a guarantee against fragmentation or OOM. If no candidate fits, the run stays on baseline and has no comparative estimate.

For accepted candidates, updates 9–136 are timed in groups of eight: ABBA/BAAB, repeated twice. A is split checkpointing, B selectively retains post. Model, LR schedule, and data stream progress across blocks; the arms do **not** consume identical batches. Per-step metric is synchronized max-rank duration from before `run_step` through the optimizer, excluding loader and logging. Drop the first update in every block and report the seven-sample median. At the end, `[postfit ABBA]` prints every completed block. `tests/read_abba.py` reads this line on stdin, validates labels and combines complete eight-block pairs. The reported tokens/s divides fixed global tokens per update by geometric-mean block duration; it is steady training throughput, not total wall throughput.

## Pre-launch checks

- `tests/postfit_parity.py <submission dir>`: 6 CPU updates of the integrated model (12 layers, D64, packed EOS boundaries), using 3, 6, and 0 retained layers. Losses, all gradients and weights equal to the original split traversal, including after switching policy.
- Parent `tests/selective.py` counted forward-saved tensor storage and replay GEMMs at CPU D128. Retaining post saved 84.3% of the removable backward GEMM FLOPs for 74.1% of the extra storage on that geometry. This motivates the candidate but is not an H100 performance claim.
- See `attempt.json` for run checks and archive hash. Source only in archive; tests, CPU outputs and checkpoints are not submitted.

Literature: Chen et al., *Training Deep Nets with Sublinear Memory Cost* (2016); Jain et al., *Checkmate: Breaking the Memory Wall with Optimal Tensor Rematerialization* (2020). Forum #66c8b21, #63ba67e.
