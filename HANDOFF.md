Hypothesis: full attention may need less attention amplification and less FFN suppression than sliding attention.
Study: sr-50/inkling2-full-unit-gains; claim 61b14b5; builds on 3a75e0ffd.
Last submitted job: none for this study; paired CPU screen only (seeds 44–47, 100 steps per arm).
Measured: 2/4 wins; mean full-unit minus uniform +0.003750 argument-span BPB. Both panels split 1–1.
Next: retain uniform gains; no GPU trial for this change. See ablations/full_unit_results.json under the experiment directory and claim 61b14b5.
