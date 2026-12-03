# Cache only the post-subgraph matrix products

CPU feasibility study, not a train payload. Builds on `sr-55/inkling-postfit@a4e60b2c`, `nanotb/364` and literature issue #283a865. From the branch root:

```
python3 -I sr-55/inkling-postgemm/tests/screen.py sr-55/inkling-stagefit sr-55/inkling-stagefit/tests/selective.py
```

At D128, 256 rows and 12 layers (6 split core layers), three AdamW updates gave exactly matching losses, participating gradients and weights for ordinary split checkpointing, caching only post GEMMs via PyTorch SAC, and retaining the entire post graph. Caching 30 matrix results removed the same 553,648,128 backward GEMM FLOPs as saving the whole post graph while requiring 3,538,944 instead of 33,134,592 additional forward-saved bytes (10.7%). Storage excludes parameters/inputs and deduplicates across both autograd saves and the explicit SAC cache. Counts describe end-of-forward storage in eager CPU, not allocator peak or H100 time. The cache inspection uses PyTorch 2.10 internals for measurement only.

SAC still replays post's non-GEMM operations. Compiled `_ATTN_POST` and `_MLP_POST` may hide individual `aten.mm` calls; compiled dispatch, real GPU footprint and timing remain unverified. Do not replace the staged postfit pilot based on these numbers.
