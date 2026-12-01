# Inline packed-document endpoints in sr-72 fused attention

Builds-on: sr-72/d-inkling-attn@72e23db (all attention tile math, striped lag gradients, autograd integration, and base offline compile configuration); sr-56/inkling-tile-endpoints@da1d0ad6 (endpoint identity). Claim #dcd64c5. Prepared module, not a submission.

`inline_attention.inkling_attn_fused` keeps sr-72's public signature. Instead of preparing two bound arrays per forward and saving them in the autograd context, fwd and dq read `doc_start[m0]`, apply the sliding lower cutoff if needed, and round down to the KV tile. Dkv reads the exclusive end at `min(n0+BN-1,N-1)` and applies the sliding upper cutoff there. Valid contiguous packed documents have nondecreasing start/end; so do their pointwise maxima/minima with the window cutoffs. This computes the same bound, including on a partial final tile. The original token-level masks remain. Not a generic arbitrary-mask optimization. Assumes contiguous document arrays as in the parent kernel.

For N=65536 and 64x64 tiles this removes two saved 1024-element int32 arrays (8192 bytes per attention invocation, not peak-memory savings) and all host-side Torch bounds operations. It still loads a scalar bound per program, now from token metadata. Cache behavior, added integer instructions and register pressure matter.

## Checks

Export `sr-72/d-inkling-attn/inkling_attn_fused.py` at `72e23db` into a fresh empty directory. Pass its absolute path as the only argument to each script. Run `TRITON_INTERPRET=1 python -IB /path/to/check.py /path/to/parent.py` and `python -IB /path/to/compile_sm90.py /path/to/parent.py` from outside that directory. Torch 2.10, Triton 3.6, no CUDA device.

- **FP32 CPU interpreter**: two seeds, eight AdamW updates per seed, N=143, H4/KV2, HD16, REL32. Single/multiple documents, cuts next to tile boundaries, partial last tile, sliding/full, window 1/37/257. Every forward tensor, loss, all six gradients and all six updated input tensors matched the parent exactly after every step. This trains the attention inputs in a fixture, not an LM. Median paired parent/inline wall ratios excluding step 0: 1.002x and 1.096x (forward, loss and backward, excluding optimizer). Ratios of separate medians differ; interpreter timings are noisy and do not predict device speed.
- **Offline sm90 BF16**: full and sliding fwd, dq, dkv compiled, GQA3, HD64, DR16, REL1024, 64x64, 8 warps/2 stages. Cubin registers fwd 255→254, dq/dkv remain 255. STACK bytes for fwd 0→0, dkv 816→816; dq sliding 728→712 but full 624→640. Compilation is not device numerical validation, occupancy measurement, or timing.

Keep parent for production until a matched H100 test checks BF16 errors and compares time **including** bound preparation, at the same mode, dtype, tile, N and document layout. Compare against both the original and the standalone endpoint helper. No change to the frozen sr-56 launch candidate, no dev access or BPB claim.
