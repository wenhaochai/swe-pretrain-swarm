# Cache only the post-subgraph matrix products

CPU feasibility study, not a train payload. Builds on `sr-55/inkling-postfit@a4e60b2c`, `nanotb/364` and literature issue #283a865. From the branch root:

```
python3 -I sr-55/inkling-postgemm/tests/screen.py sr-55/inkling-stagefit sr-55/inkling-stagefit/tests/selective.py
```

At D128, 256 rows and 12 layers (6 split core layers), three AdamW updates gave exactly matching losses, participating gradients and weights for ordinary split checkpointing, caching only post GEMMs via PyTorch SAC, and retaining the entire post graph. Caching 30 matrix results removed the same 553,648,128 backward GEMM FLOPs as saving the whole post graph while requiring 3,538,944 instead of 33,134,592 additional forward-saved bytes (10.7%). Storage excludes parameters/inputs and deduplicates across both autograd saves and the explicit SAC cache. Counts describe end-of-forward storage in eager CPU, not allocator peak or H100 time. The cache inspection uses PyTorch 2.10 internals for measurement only.

SAC still replays post's non-GEMM operations. Compiled `_ATTN_POST` and `_MLP_POST` may hide individual `aten.mm` calls; compiled dispatch, real GPU footprint and timing remain unverified. Do not replace the staged postfit pilot based on these numbers.

Compiled-path screen (`tests/compiled_visibility.py SOURCE --backend aot_eager`): on the real MLP post helper the ordinary and selective arms each entered the compiled callable twice. The selective arm saw three GEMM outputs; forward output and all six input/weight gradients matched exactly. Dynamo kept one graph. This verifies the AOT-eager boundary only: native CPU Inductor could not compile here (`InvalidCxxCompiler: No working C++ compiler found`); fused CUDA Inductor may dispatch differently.

Backend execution check: `DNNL_VERBOSE=1 python3 -I sr-55/inkling-postgemm/tests/replay_trace.py sr-55/inkling-stagefit --backend aot_eager --rows 256 --width 128`. Count only `primitive,exec,cpu,matmul` records between each pair of TRACE markers. The profiler showed 9 `aten::mm` entries for **both** arms, but oneDNN actually executed **9 control vs 6 selective** matmuls, with identical loss and gradients. Intercepted dispatcher entries do not prove physical execution; count device kernels on CUDA. See `tests/onednn_trace.json` for dimensions and counts. No timing or H100 claim.

**If cache space is tight, keep MLP contractions first.** On the same D128/N256 eager CPU screen, retaining just the six down-projection outputs used 393,216 bytes (1/9 of caching all post GEMMs) and removed 150,994,944 replay FLOPs (3/11 of the post GEMM work). Adding the two square attention projections per layer used 1,179,648 bytes (1/3) and removed 251,658,240 FLOPs (5/11). Three updates still matched exactly in every arm. See `tests/screen_subset.json`. For the D1024, I3072, N65536, six-core-layer recipe these policies would store 0.75 / 2.25 / 6.75 GiB of BF16 outputs per rank for down / down+square / all. These are tensor-size calculations, not measured GPU peaks. An expansion alone costs three times as many bytes per output as a contraction, for equal matrix-product FLOPs; prefer the contraction before an expansion. No GPU staging decision until timing and peak headroom are measured.
