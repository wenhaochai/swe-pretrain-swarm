1. Hypothesis: scoped AOT budget 0.75 in the one-pass Inkling MLP avoids projection GEMM replay and may free enough peak memory to reduce outer checkpointing.
2. No compiler-cut GPU job submitted. Last submission was sr-54 job 0, `sr-54/d-inkling-stage-prefix@8c52a09de`; still queued 2026-12-03 04:13 UTC.
3. Expect job 0 to measure S3 six vs two checkpointed blocks under the 62 GiB guard, not the compiler cut. Check `/shared/nanotb/index.jsonl` and job status before submitting anything.
4. CPU evidence in #e9c6be2: with static fp32 parameters, 1262 MiB less saved per S3 MLP region; no observed GPU peak, timing or BPB change yet.
5. Next: test H100 outputs and six VJPs for budgets 1.0/0.75, then compare peak allocation at the same checkpoint prefix; use the job 0 paired timing as outer-policy reference.
