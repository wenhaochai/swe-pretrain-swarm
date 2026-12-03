Hypothesis: sr-32's split full-attention implementation preserves packed-document and relative-bias semantics across near/far and tile boundaries.
Job 1 (12→18) still queued at 08:59 UTC Dec 3; matched control nanotb/425 = 0.15913126 in 3408.81 s. Fixed 12 staged, not submitted.
CPU parity passed on four FP32 packs (4Q/2KV, D32, relative extents 32/64/1024) against a document-local FP64 dense oracle, including output and all six gradients.
Worst absolute output/gradient errors 9.54e−7/5.73e−6. Triton-interpreted near and reference far; no CUDA FA, BF16, H100 timing, end-to-end training, or dev score tested.
Poll job 1, verify terminal result and restoration/exposure before fixed-12 dispatch. Do not alter either matched depth archive; any kernel port needs a separate GPU execution and timing check.
