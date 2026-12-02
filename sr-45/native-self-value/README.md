# Native Qwen: current-token value interpolation (e0d4f0e)

Each query head learns one zero-initialized scalar `s` that changes its attention output from `a` to `a + tanh(s) * (v_current - a)` before the existing receiver gate. Current-token V is shared over each GQA group. No extra attention matrix, token features, or changes to the sampler. This is an affine mixture, not necessarily convex.

On 32 fit TRAIN sessions (indices 128:160), both arms ran 64 steps, 65,536 input positions, from scratch with the native NorMuonH trainer. Both use embedding init `.02`, O and FFN-down radius `.25`, and no PMI. The 12 held sessions have distinct nonempty repository keys excluded from the fit sessions and at least four complete argument spans. Identical runtime tokenizer bytes and exact initial metrics. All argument spans, including later calls, contribute to the primary metric (186,469 held bytes).

| argument BPB | baseline | + self-value |
|---|---:|---:|
| Initial, all | 5.331731 | 5.331731 |
| Step 64, all | 3.649303 | 3.649442 |
| Step 64, first four calls | 3.288543 | 3.288180 |
| Step 64, remaining calls | 3.661373 | 3.661529 |

Treatment minus baseline +0.000139, 8/12 sessions improved, paired session interval [-0.002158,+0.002977] conditional on the fitted pair. Learned coefficients ranged from -0.12277 to +0.07673. Missed the preregistered 0.01 BPB improvement threshold. Do not promote. Miniature CPU model at T256→512; neither official Dev nor a 32K speed test. The external extra TRAIN subsets were not used. Do not package this diagnostic or its results.
