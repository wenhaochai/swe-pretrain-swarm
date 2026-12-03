Hypothesis: 1p 12L Inkling + Smear + samplerfix + SPLIT_FAR (sr-65 kernel) + runtime per-stage/partial ckpt + BLMV -> ~6k steps, < 0.145 dev BPB.
Code: sr-69/exp10-inkling1p-ckptstage-blmv-60m/ (mirror of /workspace/exp10); SPLIT_FAR added 2026-12-03 03:00 UTC, CPU smoke in progress.
Last job: exp09 = job 0 (sha 8e2b7559, queued since 2026-12-02 23:45), paired vs nanotb/364 0.14900; exp10 not yet submitted.
Next: pack exp10 -> sub10.tar.gz, submit when job 0 leaves queue, set attempt.json job/sha; record exp09 result on #9f2ca55.
Then exp11: port GAU stack (sysmacro tokenizer, extra data+anneal, DualSurface) onto this 1p trunk (owner directive 02:45).
