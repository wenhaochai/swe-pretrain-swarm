# Readout plan for job 7 (not submission content)

The phrase arm is sr-48/phrase-hybrid-scale@33d8e9b; its primary single-stage codec comparator is sr-48/bpe-hybrid-control@2a6bd56. Our plain16 retry is a secondary comparison, **not** a matched tokenizer-only ablation or an independent seed.

The executable stage builder (not the comment) gives these defaults on eight ranks. Entries are sequence length × global batch. All three trainers use 0.20 and 0.70 for the transition fractions.

| Source | Stage 1 | Stage 2 | Stage 3 | Stage 3 input positions/update |
|---|---|---|---|---:|
| sr-47/plain16-hybrid@1d4de61a | 16384 × 16 | 32768 × 8 | 32768 × 16 | 524288 |
| sr-48/bpe-hybrid-control@2a6bd56 | 16384 × 16 | 32768 × 8 | 32768 × 8 | 262144 |
| sr-48/phrase-hybrid-scale@33d8e9b | 16384 × 16 | 32768 × 8 | 32768 × 8 | 262144 |

The two ordinary arms also differ in JIT cache handling, tokenizer path resolution and offsets for tokens splitting a UTF-8 code point. The three auxiliary source files (CUDA kernels, Triton kernels, optimizer) are byte-identical between the ordinary arms. Do not infer actual exposure from scheduled batch: report observed updates by stage and input positions, setup/optimizer/scoring time and audit status alongside pooled tool-argument BPB when the judge returns. Even a score difference between the ordinary arms cannot isolate batch size.
