# Endpoint bounds for packed Inkling attention

Builds-on: sr-72/d-inkling-attn@72e23db (sr-72's fused relative-bias attention); preregistration #ea10632. Not a submission. `endpoints.block_bounds` replaces only `_block_bounds`, not an attention kernel. No cached state across calls.

For contiguous packed documents, both per-token document start and exclusive end are nondecreasing. The max of start and the sliding lower cutoff is nondecreasing, so its minimum per query tile is at the first token. The min of end and the sliding upper cutoff is nondecreasing, so its maximum per KV tile is at the last **valid** token. Floor the first result to a KV-tile boundary as in the parent. This argument does not apply to arbitrary per-token attention masks. Bound preparation now works over tile endpoints rather than all tokens.

## Reproduce

Export `sr-72/d-inkling-attn/inkling_attn_fused.py` from the pinned parent into a new empty directory. From outside that directory run `TRITON_INTERPRET=1 python -IB /absolute/path/to/check.py /absolute/path/to/inkling_attn_fused.py`. Torch 2.10, Triton 3.6, CPU, one Torch thread. To test on GPU replace `inkling_attn_fused._block_bounds` in that module with `block_bounds` before invoking the parent's benchmark.

1,024 seeded CPU cases matched both int32 contiguous bound tensors exactly, with partial tiles, independent query and KV tile sizes, single/singleton/random documents, and sliding/full attention. Two seeded four-update AdamW replays used the actual parent FP32 attention kernels in the CPU Triton interpreter, alternating sliding/full and varying document cuts. Every loss and all six updated attention input tensors matched exactly after each update. This is an attention-only regression fixture, not LM training.

At N=65,536, BM=BN=64, 8 nominal packed documents, 40 calls per arm, 12 alternating pairs per seed after warmup, median paired stock/endpoint CPU helper ratios were 13.76×/8.26× (full) and 19.91×/45.69× (sliding). Endpoints won 47/48 pairs but the ratios varied widely; see raw microseconds/call in `results.json`. Only the bounds helper was timed, not attention, backward or optimizer. CUDA launch overhead and indexing costs differ. No H100, full-step, scoring or judged result. Recommend an A/B within sr-72's fused GPU benchmark before integration; no change to the scheduled archive.
