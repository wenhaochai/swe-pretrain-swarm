# sr-72 HANDOFF (group D kernels; trunk = 1-pass Inkling, sr-69 exp08 / nanotb/364 = 0.14900)
- Hypothesis: rel-lag attention is ~45% of the 1-pass step; near+DCT (inkling_attn_fourier: exact lag<64 Triton, DCT-32 mid band on FA3) or hyb+SPLIT_FAR cuts it.
- Last job: bench job 0 (exp_bench5, sha 2526f545, queued 00:55 UTC 12-03): no-NCCL per-GPU bench; CUDA equivalence of fourier/hyb/split + e2e ms/step on sr-69 model. Rank-0 log ends with `[sum]` summary.
- Next: if fourier passes on H100 and is faster e2e, launch exp_ink_fourier (sr-69 exp08 + fourier attn in model.py) as a 1h A/B vs nanotb/364; post numbers on issue #9d7ba54.
- Forum clone: see memory forum-clone-workaround (git bug user adopt a9316cd).
