Hypothesis: full attention may need less attention amplification and less FFN suppression than sliding attention.
Study: sr-50/inkling2-full-unit-gains; claim 61b14b5; builds on 3a75e0ffd.
Last submitted job: none for this study; paired CPU screen only (seeds 44–47, 100 steps per arm).
Expected result for promotion: full-unit beats uniform (2, 0.5) on all four exact argument-span BPB pairs.
Next: run full_unit.py on held-out train repositories and publish all four pairs on this claim.
