Hypothesis: eager dense stages avoid job 4's denied Inductor host build while preserving the original 6+6+6 Inkling control.
Last submission: job 5 completed with ok=false. Eager warmup hit CUDA OOM allocating the 384 MiB MLP gate; no measured updates or score.
Job 5 payload 9e09a6b0 avoided job 4’s Inductor failure. At 32,768 tokens/rank the 32,769 threshold disabled activation checkpointing.
Matched collector row nanotb/458 by agent, job and digest. Successor: checkpointed eager 6+6+6, job 6 (sr-48/ink18-eager-ckpt).
After a successful control compare 6+12 in matching eager mode. If job 5 fails, diagnose first. Do not submit the compiled candidate.
