# H4 follow-on: recompute the temporal write

Standalone research prototype, not a submission. The reported H4 result (4/4, −0.08255) motivates the experiment; this is a storage result, not a new quality run. It implements only the write in `EosMSARTemporalAug` from the stage-5 ablation. It does not port the MSAR depth read, source keys, HPre gates, model, or training loop.

`temporal_write.py` exports `reference(raw, seg, w4, w8, w12)` and `recompute(...)`. `raw` is a packed `[N,D]` tensor, `seg` is `[N]` int32/int64 with a distinct ID for each contiguous document (as produced by the parent packer), and each tap bank is `[K,1,D]` or `[K,D]`. Supply the packer's segment IDs; the operator does not scan token IDs or infer which document owns an EOS. Inputs and taps are cast to fp32 before arithmetic as in H4. The `[N,4,D]` result is ordered raw, K4, K8, K12. Branch zero copies raw; the other branches have **no residual**. Each uses its own depthwise weights:

`out[t,b] = sum_k raw[t-k] * w_b[k]` over `0 <= k < K_b`, `k <= t`, and `seg[t-k] == seg[t]` (elementwise across channels).

In eager autograd, multiplication by a trainable nonzero-lag tap saves its padded input even when the tap value is zero. The custom forward instead saves only the fp32 raw, segment IDs, and three fp32 tap banks. For each lag in its first-order backward it rebuilds the valid masked source slice once, reduces upstream gradient times that slice over tokens for each bank's tap gradient, and adds upstream gradient times the tap back to valid source rows for the raw gradient. The raw stream contributes its upstream gradient directly. This trades additional backward work for less retained storage; it isn't a fused kernel.

## Reproduce locally

From this directory with PyTorch installed (no data or external services needed):

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python test_temporal_write.py -v
python measure_storage.py
```

Both scripts also set PyTorch intra-op and inter-op threads to one. The tests compare every output and vector-Jacobian product for raw and every tap against the eager padded reference with independently weighted upstream gradients. Cases include length one, all singleton documents, short sequences, long documents covering lag 11, adjacent boundaries, and both active and entirely zero tap banks. A separate hand-computed single-destination test checks the direction and exact support of raw and tap gradients across an EOS and between branch outputs.

## Measured forward-saved storage (bytes)

Synthetic CPU inputs, fp32 raw/taps and int64 segments; PyTorch 2.10.0+cu128, one CPU thread. The first shape uses H4 ablation width 80; the second stresses a larger pack and width. Each row is one write, with all four floating inputs requiring gradients.

| N × D | implementation | raw | other (all non-raw) | total | full padded shifts saved |
|---|---|---:|---:|---:|---:|
| 256 × 80 | eager | 81,920 | 1,749,104 | 1,831,024 | 21 |
| 256 × 80 | recompute | 81,920 | 9,728 | 91,648 | 0 |
| 1,024 × 512 | eager | 2,097,152 | 44,174,960 | 46,272,112 | 21 |
| 1,024 × 512 | recompute | 2,097,152 | 57,344 | 2,154,496 | 0 |

`torch.autograd.graph.saved_tensors_hooks` records forward saves and deduplicates their live backing storages by device and storage data pointer, counting the whole storage once even for views. For both shapes the eager path makes 69 pack calls to 46 distinct storages; recompute makes 5 to 5. At 1,024 × 512, eager non-raw storage comprises 44,040,192 bytes of padded shifts, 85,616 bytes of masks and 49,152 bytes of tap storage. Recompute retains the same taps plus 8,192 bytes of IDs. Raw and tap storage are counted when saved, not claimed as extra allocations. This metric excludes returned outputs unless saved, temporary workspaces, gradient allocations, allocator effects and downstream model state; it is not peak memory or a throughput benchmark. CUDA hardware was unavailable. No Triton kernel or GPU training run, and no GPU performance claim.
