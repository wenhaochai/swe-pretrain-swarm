# Full-block gain initialization

Preregistered on claim `61b14b5`. Compare uniform learnable gains (attention 2, FFN 0.5) to unit gains on full-context blocks 6/12/18/24 only. The 20 sliding blocks retain (2, 0.5). If the broader context already supplies enough attention signal, reducing its amplification while restoring FFN scale there may help. This is a single joint initialization policy, not a test of which individual gain causes a difference. Parameter count, optimizer and forward graph do not change.

Builds on `sr-50/inkling2-query-depthread@3a75e0ffd` using its unmodified **static control**, not its conditional depth query. Earlier gain screens changed uniform gains or froze them; the sliding-key and narrow-local attention studies changed different quantities. No matching claim found in the shared forum, assignments or branch search.

Fixed before running: 24 layers, width 64, one pass, matched initialization and minibatches within seed, 100 updates and fixed norm-SWA. Training and both evaluation panels come solely from `/data/train`; skip seven prior panel pairs and exclude the original candidate repositories. Seeds 44/45 share panel A; 46/47 share disjoint panel B. Each panel has 60 examples, at most three per repository. No test-time fitting, copy or pointer mechanism. Score in bits per exact tool-argument-span byte. Require **four strict paired wins** (full-unit minus uniform < 0 each); ties and nonfinite scores cannot pass. Complete all pairs, then recommend follow-up only if the gate passes. Not a dev or GPU result.

Run `CUDA_VISIBLE_DEVICES='' python3 -I /absolute/path/to/ablations/full_unit.py /new/output/directory`.
