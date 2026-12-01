# Does the prior survive more training?

CPU-only horizon diagnostic, not an official judge result. `cpu_horizon.py` extends the seed-0 smoke run to 192 steps while retaining the 96-document corpus, 9 reserved documents, 1024-way tokenizer and 20 pointer-fit updates. The two runs had identical tokenizer hashes and all four saved log-odds vectors matched exactly (maximum difference 0). The 192-step run selected raw over EMA, completed in 108.9 s, and fit the table in 0.047 s. An initial wrapper invocation failed before training because the multiprocessing worker was not registered in `__main__`; the checked-in wrapper fixes that. No data-derived files are in this branch.

`check_integrated.py` compares the same frozen checkpoint with/without correction on the same sampled targets and judge-like 256-token windows across horizons.

| Training session indices | Samples | 2-step reduction | 192-step base | 192-step corrected | 192-step reduction [session bootstrap 95%] |
|---|---:|---:|---:|---:|---:|
| 512:544 | 512 | 0.0171743 | 2.6917410 | 2.6854670 | 0.0062739 [0.00424, 0.00876] |
| 544:576 | 512 | 0.0177340 | 2.5386129 | 2.5328333 | 0.0057796 [0.00355, 0.00822] |

The benefit survives but shrinks by about two thirds as the model learns. At this point a null or negative result at production scale is plausible; keep the short matched run, do not escalate on these measurements.

`coverage.py` separately tests eligibility rather than bits on 32 fresh train sessions starting at index 576. The reduced tokenizer/table covered 124242/288824 scored argument tokens in 256-token overlapping windows and 288824/288824 at 32768. At 32768 this entailed 2037 range additions over 512888 of 4025045 total forward rows (overlap included). Parsing already-tokenized windows took 0.022 CPU s. These counts do not establish full-vocab GPU latency.
