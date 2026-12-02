# Tail clear does not require retuning dQ/dRel to avoid spills

Compare the materialized dQ/dRel parent `sr-53/inkling-dkv-rolled@03a1fddc8` with `sr-53/inkling-drel-tail-clear@60e761f27`. For each source, intercept actual custom Function launch arguments (N2048, H6/KV2, D64, relative extent and window 1024, 64x64 tile, split at 65). Bind the production-like BF16 argument types and alignment using Triton 3.6.0, varying only warps/stages before offline SM90 compilation. Reassemble the generated PTX using verbose ptxas 12.8. No native launch; input values and stub outputs do not test arithmetic. An initial diagnostic errored looking up the sliding flag by name in the compiler constant dictionary; the working version keys by the actual launch keyword and compares both arms' full bound signatures/options.

Registers/thread listed as parent → candidate. Both arms had **zero stack frame, zero spill stores and zero spill loads** under all configurations. Shared memory is identical within each row.

| Warps / stages | Full | Sliding | Shared B | Raw upper bound blocks/SM |
|---|---:|---:|---:|---:|
| 4 / 2 (actual trainer) | 240 → 239 | 239 → 237 | 51,200 | 2 |
| 4 / 1 | 246 → 247 | 253 → 248 | 34,816 | 2 |
| 8 / 2 | 195 → 195 | 206 → 206 | 57,344 | 1 |
| 8 / 1 | 200 → 200 | 197 → 195 | 40,960 | 1 |

The upper bound divides raw SM90 capacities by per-block requirements (65,536 registers, 228 KiB shared, 64 warps, 32 block slots). Not an occupancy measurement. The block bound halves at 8 warps, so the raw active-warp ceiling is 8 in either case. Retain 4 warps / 2 stages for a future native parent-vs-tail comparison: no baseline spill problem was exposed. The earlier 42.65% reduction in *logical dRel stores* is not measured bandwidth or speed. A native timing must include both output initialization and the kernel, not just the kernel. No production files changed on this branch.

```
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check_drel_resources.py /path/to/03a1fddc8/sr-53/inkling-dkv-pilot
```
