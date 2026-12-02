# Preserve FP32 logits, avoid a redundant staging buffer

Issue `218664d`; parent `sr-53/macro-static-agreement@b16c18d1`. In `_M.logits`, return the cast projection directly if all positions fit in one head chunk. Otherwise keep the identical 4096-row matmuls but copy each result directly to its float32 destination; a separate `.float()` temporary is unnecessary. No scoring dtype, chunk size, hidden calculation or cross-window state changes. Unlike `sr-53/inkling-score-head`, this does not return BF16 scores.

On CPU, the two actual projection tails matched all output bytes, shape, dtype and stride for FP32 and BF16 inputs at 1, 4095, 4096, 4097 and 8193 positions (D64, V1024). At 4096 positions the profiler's sum of positive self CPU allocation bytes fell from 32 to 16 MiB (FP32) and 40 to 24 MiB (BF16). At 4097 the FP32 total was unchanged; BF16 was 41,953,280 → 25,171,968 bytes. These are cumulative allocations in the extracted projection tail only, not RSS, peak memory or CUDA allocations. CPU profiling emitted a GPU device-count warning on this GPU-less host; no GPU metrics were used.

Reloaded the same train-only D64/V1024 checkpoint for both actual scorers. Under both CPU dtype settings, exact full logits at 289, 4096 and 4113 positions; exact per-token bits on three 289-token train crops at window 128; causal and stateless checks passed. Six alternating pairs each. Median full-call process CPU ms:

| input B×T | FP32 original → candidate | BF16-test original → candidate |
|---|---:|---:|
| 1×289 | 5.628 → 5.412 | 10.975 → 11.127 |
| 8×512 | 66.657 → 60.485 | 115.932 → 109.161 |
| 9×457 | 71.622 → 72.048 | 119.998 → 117.343 |

Timing is mixed; no general scorer speedup established. B>1 exercises the output chunk boundary without changing the fixture checkpoint's context. Neither these batch shapes nor CPU kernels measure judged 32K H100 windows. This change is not in job 4 or the staged scan-only experiment. Reproduce with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python3 -IB check.py RUN` using a local `static-scan-replay` diagnostic run. Do not package the checkpoint.
