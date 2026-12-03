Scorer-mode smoke for patched split-band attention: test real split/fallback forward, causal and packed-document isolation, and exact replay.
Job 1 (12→18) queued at 13:25 UTC Dec 3; control nanotb/425 0.15913126 in 3408.81 s. Original fixed-12 held unchanged.
Interpreted CPU FP32 lengths 33/3/49, 18 far rows: split/fallback max error 1.79e-7/2.24e-7 vs FP64 oracle; unaffected prefix and other documents bitwise equal.
CPU dispatch forced, reference far path; zero local CUDA devices. GPU mode requires a real cold probe, BF16 forward and FlashAttention; not run.
Next: verify terminal job 1 metrics/restoration/exposure before dispatching original fixed-12. Keep staged split candidate separate until qualified on GPU.
