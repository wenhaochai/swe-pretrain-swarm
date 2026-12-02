# Train-only audit of capped validation windows

Run `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=2 python3 -I -B coverage.py /path/to/inkling2-hydra-sysmacro-60m`. The script refits the candidate tokenizer on 192 main training sessions from distinct repositories, then evaluates 48 sessions from 48 other repositories, all drawn from the first 1,024 main train rows. No dev access, checkpoint reuse, or GPU inference. Actual restricted vocabulary: 29,440. This audits the **window policy**, not the exact panel or tokenizer chosen in a production run.

The first two 32K windows with half stride captured 559,388/1,040,697 argument bytes (53.75%). Fourteen trajectories extended past the second window. All early-window argument target positions agreed between the trainer's categories 6/7 and the judge. The tagger's summed token-piece lengths were 557,936 versus the literal 559,388 span bytes. A fixed denominator alone cannot reverse a candidate ranking on a fixed mask.

We tested an alternative using two simple fit-only unigram distributions, **not** actual model checkpoints. Sample nonempty windows throughout each trajectory by stratified draws proportional to the number of argument targets. Freeze the sampled plan across candidates and weight loss sums by inverse selection probability. Divide by the complete panel's known span bytes. Allow no more expensive model windows per document than its first-two-window baseline. This can handle repeated draws with one execution and a multiplicity weight. Documents with no early targets need an explicit nonzero budget or a separate stratum (there were none in this panel).

| Surrogate distribution | Full 118 windows | Prefix count-extrapolation, 72 windows | Sampled mean over 256 plans | Single-plan RMSE |
|---|---:|---:|---:|---:|
| All-token unigram | 3.04147 | 3.02179 | 3.04094 | 0.00522 |
| Argument-only unigram | 2.91975 | 2.88390 | 2.91795 | 0.01123 |

The prefix column scales its observed mean bits per argument **token** to the full token/byte ratio to isolate window bias; it is not the trainer's printed BPB. Sampling used 71.19 distinct windows on average, not a measured H100 time. Enumeration and tokenization overhead are not included. The two surrogate distributions kept the same ordering under full and prefix evaluation; there is no proven checkpoint-selection gain. Test on actual raw/SWA checkpoints before promoting. `window_pps.py` includes synthetic estimator tests. Sources and aggregate results only.
