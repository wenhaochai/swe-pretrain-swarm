1. Job 10 ([V2][130m] O-EmbSliceAdamH smoke, #3961812): nanotb/632 ok=True, 321.99 ms/step, 18.44 GiB, all checks=True.
2. Job 11 queued: FRAC=0.1 O-EmbSliceAdamH s0 (156446db, 12034 steps); s1 (d0d3932d, 11987 steps) staged 0s behind.
3. Expanded v2_130m_merge kit to 25 bit-exact components: 20 quality/knockout flags + 5 file-disjoint Group D kernels (G1..G4,G6).
4. Verified IEEE-754 parity vs Wave-1 branches (snake_qfix, smem_49k, lex_idcore, O2, O5_1msqrt, D5, O1/O1b) + CPU DDP + score.run.
5. Linked smoke/s0/s1 attempt.json sha256s; slot joins Group C seed-split MERGE + coupled LOO immediately after Job 12.
