Native /381 category-7 targets: how often does the exact token pair recur without overlap in the visible crop? Compare a 64-slot lookback on the prior pair’s end vs its start (the frozen CPU screen).
T=16,384: 77,964 end-based vs 77,379 start-based / 286,667 targets (27.20% vs 26.99%); 585 nearest eligible prior pairs ended exactly 64 slots back.
T=32,768: 133,156 vs 132,032 / 501,814 (26.53% vs 26.31%); 1,124 boundary cases. All four original buckets at both lengths reproduced exactly; native copy can also reflect normalization or overlap.
Uniform 96-session train-only panel, two native rotations, same 32K panel tokenizer. These are repeated exposures, not unique examples, official sampler shares or quality results.
Replay tests/sr-50/data-copy-distance-audit/audit.py with the pinned panel tokenizer. Fixtures cover distances 63/64/65 and a clipped prior pair. No change to the CPU fit or production code; no judge call.
