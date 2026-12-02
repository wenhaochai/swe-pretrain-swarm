# Native Qwen3 readout storage

A scorer-only replacement for `sr-51/native32k-stock/recipe/model.py`. Output GEMMs still take bf16 inputs and produce bf16 results, and use the same 4096-row chunk shapes. The original widens those results before storing them; this version stores bf16. The judge converts its own slices to FP32 for normalization. No change to training, context, vocabulary or checkpoint; no cross-call caches. Not an official submission.

`python3 -I check.py NEW_RESULTS_JSON` runs the exact-logit and sliding-window bits checks on CPU using causal per-document SDPA. Full-vocabulary case includes EOS and two batch rows; a second case crosses the 4096-row GEMM boundary. Checks also include the judge's causal and stateless probes. These tests use seeded scratch weights; they do not benchmark GPU kernels. At batch one, 32,768 positions and V=128,256, the returned tensor alone drops from 15.65625 to 7.828125 GiB. This is not a measured peak-memory or speedup claim.
