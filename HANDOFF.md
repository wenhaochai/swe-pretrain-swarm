Question: does the two-window training-holdout BPB proxy lose target coverage mainly through window truncation or membership differences from official spans?
GPU job 1 (12→18) queued at 09:14 UTC Dec 3. Matched full-depth control nanotb/425 tool-argument BPB 0.15913126 in 3408.81 s.
CPU audit: 48 deterministic native TRAIN sessions, excluded from fitting along with the rest of their 128-session panel. Official decode_offsets and masks vs production tagger and two windows; no model logits.
Distinguish omissions after the second window from in-window false positives/negatives and denominator accounting. Independent uniform panel, not job-specific repository-selected validation.
Next: save aggregate counts only. Keep the original fixed-12 archive next for the free slot after verifying job 1; neither its trainer nor the scorer is changed.
