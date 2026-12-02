# Return native projection dtype through the unchanged judge

Claim `193a2a7`. Adapt the scoring idea from `sr-53/inkling-score-head@c9f10533` to the static macro scorer. Unlike an unconditional BF16 head, the candidate keeps a float32 trunk's projection float32. If the trunk and projection already use BF16, return those exact values, not a separately rounded FP32 projection. Same matmul operands and 4096-row partitions. The judge selects positions and widens to FP32 before normalization. Neither the judge nor training is changed.

Three arms: original `b16c18d1` (A), `static-logit-output@11f7bddb` retaining FP32 results (B), native output (C). Reload the same train-only D64/V1024 checkpoint. Three 769-token train crops at context 512 had identical per-token bit arrays for all arms under FP32 and CPU BF16-test mode. Full logits compared after widening to float32, byte for byte, for 512, 4096 and 4113 positions. Verified actual returned dtype. All causal and stateless probes reported max diff 0. Additionally exercised a **synthetic head-only** wrapper with real `token_bits`, 6500 positions and context 4097: crosses the projection and normalization chunk boundaries as well as overlapping windows. No trunk computation in that diagnostic.

Six trials per arm per scenario, covering all six orders. Medians below (A / B / C). Allocation is the sum of positive self CPU allocation bytes during a separate profiler pass of `token_bits`, not peak memory, RSS, or GPU allocation. Profiling gave a GPU device lookup warning on the CPU-only host. Full timing excludes tokenizer, model loading, and session parsing.

| Path | Cumulative allocation MB (decimal) | Process CPU ms | Elapsed ms |
|---|---:|---:|---:|
| Full, FP32 | 72.24 / 66.99 / 66.99 | 30.33 / 30.50 / 30.55 | 346.38 / 299.57 / 303.21 |
| Full, BF16 | 83.68 / 78.42 / 74.75 | 51.05 / 50.07 / 48.03 | 201.39 / 201.49 / 200.78 |
| Head-only, FP32 | 189.73 / 179.88 / 179.88 | 76.85 / 73.61 / 73.42 | 220.02 / 210.45 / 290.09 |
| Head-only, BF16 | 210.08 / 166.67 / 153.35 | 109.36 / 100.12 / 98.72 | 414.07 / 401.15 / 438.30 |

On the full BF16 replay the incremental B → C saving was 3.67 MB of cumulative allocations; C had lower wall time in only 3/6 pairs. Returned BF16 tensor bytes are halved, but full scorer allocation is not halved: the unchanged judge still widens selected rows. No H100 throughput or dev BPB claim. Not in job 4 or its staged loader-only successor.

Reproduce with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python3 -IB check.py RUN` where RUN is a local diagnostic `static-scan-replay` output. No checkpoint, fitted tokenizer or train text is published.
