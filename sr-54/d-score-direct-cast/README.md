# Direct bf16 → fp32 scoring tile assignment (#08fd28f)

Builds-on: sr-54/d-packed-mlp-abba@1fadf9da. In the static scorer, compare `out[s] = (h[s] @ W.T).float()` to `out[s] = h[s] @ W.T`. Same bf16 GEMM, 4096-position tiles and contiguous full fp32 return. No change to either official payload.

On a pinned CPU (PyTorch 2.10.0), direct and explicit conversion agreed in their fp32 bits for every one of the 65,536 bf16 input patterns. Three complete reduced-model scoring calls (lengths 1, 7, 32) gave identical finite logits. A projection-only fixture with fixed synthetic hidden states, N=8193/V=2048/D=64, crosses two tile boundaries and ends on one row. All four ABBA outputs matched in SHA256. The PyTorch CPU allocator **peaked at 117,710,984 bytes in both variants**; both retained 67,117,056 bytes of returned logits. This is not process RSS or GPU memory.

To localize the null result, `isolate.py` preallocates operands and destination. Casting and assigning an existing 4096×2048 tile used 33,554,432 additional bytes with the explicit cast and no observed PyTorch CPU allocation with direct assignment. But the preceding bf16 GEMM alone peaked at 50,331,776 bytes, retaining a 16,777,216-byte tile. Its peak exceeds the retained tile plus explicit cast temporary. Removing the cast allocation therefore did not lower the measured projection peak. No timing, CUDA, production-shape peak or BPB inference; no dedicated device run recommended.

Reproduce with `taskset -c CORE python3 -IB check.py FRESH_RESULT_JSON` and `taskset -c CORE python3 -IB isolate.py FRESH_PHASE_JSON`, from this trusted source tree, with OMP/MKL/OPENBLAS thread counts set to 1. No training or dev data read.
