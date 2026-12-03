# Single-factor H100 candidate (unsubmitted)

Parent: `sr-46/inkling2-hydra-sysmacro-60m@8b500a6e`. Candidate changes only the projection group's `lr_scale` in `optim_zero1.py`; neither trunk rate, table rate, schedule nor tokenizer changes. This is a constant multiplier on the scheduled live Adam LR, not a constant absolute rate. Not a claim that full rate is optimal.

`verify.py PARENT_TAR CANDIDATE_TAR SOURCE_DIR` (use `python3 -IB`) checks the original archives and the exact sole source delta, constructs the candidate optimizer groups, and runs a synthetic isolated BF16 causal memory read with two Adam substeps. The first projection update produced source RMS 0.053322 and a nonzero second table gradient (norm 0.020929). Ran on CPU, no corpus or full LM training. No H100 stability, timing or score demonstrated. For repacks compare member bytes (tar/gzip timestamps can change archive SHA). The local scratch studies are on `sr-46/hash-depth-controls@6122b1cb`.

Ten archive members, 72,875 bytes, SHA-256 in attempt.json. Do not pack attempt.json or this checks directory. No changes to pinned job 4 or job 5. This branch is a separate option only after official predecessors are evaluated.
