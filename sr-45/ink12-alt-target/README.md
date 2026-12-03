# Disable early alternative-token targets

Local comparison (#3206c6c). Native main CE shifts up to 10% of target probability to a tokenizer-derived alternative for eligible mapped targets, then decays the coefficient to zero by 70% of scheduled progress. This test sets only `--beta_conj_max 0`; it retains the vocabulary, mapping construction, category weights and MTP. Run `bash probe.sh SEED FIT_DIR CONTROL NEW_OUTPUT PRIOR_PANEL_DIR`. Compare pooled tool-argument BPB at exactly 96 steps, not the tiny training validation sentinel or timing.

Both local fits completed 96 updates / 49,152 tokens with the same 13 logged schedule samples, tokenizer and data summaries as their respective controls. Each panel contained 32 repos excluded from fitting; all four native scores and panel hashes reproduced. Positive change means removing the alternative target was worse.

| Seed / panel | Native | Exact-only | Difference [paired repo-bootstrap 95%] |
|---|---:|---:|---:|
| 7 original | 2.96099 | 3.00451 | +0.04352 [+0.02343,+0.05969] |
| 7 disjoint | 3.06600 | 3.09019 | +0.02419 [+0.01214,+0.03625] |
| 19 original | 3.00356 | 3.00047 | −0.00309 [−0.01870,+0.00900] |
| 19 disjoint | 3.12100 | 3.12194 | +0.00094 [−0.01584,+0.01986] |

Removing the alternative target hurt both panels at seed 7; the penalty did not replicate at seed 19. There is no consistent gain from exact-only training. Keep the native coefficient in the timed comparison. These intervals resample repositories within fixed fits, not training seeds, and do not establish full-size behavior.
