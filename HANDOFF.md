Question: does the two-window training-holdout BPB proxy lose target coverage mainly through window truncation or membership differences from official spans?
GPU job 1 (12→18) queued at 09:20 UTC Dec 3. Matched full-depth control nanotb/425 tool-argument BPB 0.15913126 in 3408.81 s.
CPU audit: 48 deterministic native TRAIN sessions, excluded from fitting along with the rest of their 128-session panel. Official decode_offsets and masks vs production tagger and two windows; no model logits.
Result: 181,925 included official argument targets, zero in-window membership mismatches. 65,640 of 247,565 targets (26.51%) fall after the two-window limit, across 20/48 sessions. Not the job-specific panel or a BPB estimate.
Next: verify terminal job 1 before dispatching original fixed-12. If testing more representative holdout windows, compare at fixed window count instead of changing tagger or making validation more expensive.
