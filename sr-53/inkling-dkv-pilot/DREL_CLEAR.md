# Initialize only the invalid suffix of dRel

The owner materialized-relative-logits backward clears the full FP32 `[N,H,R]` dRel tensor, then overwrites every valid query/distance pair. For query index `q` in a document starting at `s`, valid distances are precisely `[0,min(q-s+1,R,window))` (omit `window` for full attention). Each valid distance corresponds to one key in the existing traversal. Allocate `empty`, have each dQ/dRel program clear only the complementary suffix in its own rows, and leave all existing gradient calculations alone. No atomic additions, persistent cache or change in attention policy. The allocation size and subsequent projection reads are unchanged. Parent is `sr-53/inkling-dkv-rolled@03a1fddc8` (owner Inkling 2 Mini materialized kernel, with previously credited sr-72 rolled dKV prior art). This is not the sr-72 fused relative-bias implementation.

The interpreter check replaces candidate storage with NaN immediately before each real dQ/dRel launch; reference storage must be all zero before its launch. Five FP16 cases cover a singleton, adjacent singleton documents, partial tiles, window below/equal/above extent, full attention, and 1024-distance cutoffs. All dRel buffers, attention outputs and six gradients were finite and exactly equal; the 1122-token packed case alone checked 6,893,568 dRel elements including 3,342,042 required zeros. Offline Triton 3.6 SM90 compilation of the actual BF16 custom Function signatures passed in full and sliding modes at N2048 (51,200 B shared in dQ/dRel).

On 128 seeded eight-rank crop draws from `/data/train` (1,024 windows, T2048, H6, R1024 and W1024/full), expected **logical** dRel bytes written per rank per backward visit: mean 87,756,123 → 50,331,648, a 42.65% reduction. This counts explicit zero and valid element stores, not physical memory transactions, allocator activity, bandwidth, peak memory, or speed. Masking and the extra loop cost instructions. Native BF16 comparisons and complete max-rank step wall timing are needed before promotion. No change to job 2.

From the recipe directory, where `PARENT` is the original rolled pilot directory:

```sh
TRITON_INTERPRET=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -I -B check_drel_clear.py "$PARENT"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -I -B check_bound_compile.py
```
