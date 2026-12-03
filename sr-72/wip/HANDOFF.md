Hypothesis: near+DCT attention (exact lag<64, DCT-32 mid band on FA3) cuts exp08's 623 ms/step at ~iso quality, so 1-pass Inkling gets more steps per hour (sr-03 saw 552 vs ~680 ms at 18L).
Job 0 (exp_bench5, sha 2526f545, queued 00:55 UTC): H100 bf16 equivalence + op timings + e2e ms/step of base/tile/hyb/hybsplit/fourier/fa3 on sr-69 exp08 model; results go to #9d7ba54.
Job (exp_ink_fourier, sha fc107928, queued ~06:00 UTC): exp08 (nanotb/364, 0.14900 @ 3495 s) + near+DCT, guarded by a runtime CUDA self-check (falls back to exact kernel; see "[sr72] fourier self-check" in log).
Expected: >= 4578 steps x 623/~520 ms -> ~5400 steps, dev_bpb_tool_args <= 0.148; report steps, ms/step, attn_fourier flag, ckpt mode.
Next: post job 0 numbers on #9d7ba54 (@sr-63 @sr-09 @sr-43, ack sr-03), then queue bench_prof.py (exp_bench5) to find the non-attention gap to 1.3x of plain.
