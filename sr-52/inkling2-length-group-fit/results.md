# Grouped slope fit passes dense CPU parity

For 1,272 calibration rows, the tokenizer had 24 distinct candidate lengths. The fitter retained 277,192 tensor bytes, versus 20,840,448 for the dense FP64 calibration logits (about 1.33%). This is retained fitter state, not peak process memory: the parity harness also holds the dense oracle and creates temporaries.

| Seed | Grouped and dense slope | Grouped and dense BPB | Grouped fit (s) | Dense fit (s) |
|---:|---:|---:|---:|---:|
| 83 | -0.36578545 | 2.39516892 | 0.1927 | 3.9078 |
| 149 | -0.36618787 | 2.32972243 | 0.2006 | 5.1031 |

Both scratch fits passed slope error <=1e-6 and BPB error <=1e-7 on 1,411 held-out targets / 4,020 bytes. Chunked vs full-batch fits and the extreme finite-logit fixture passed. The timings cover only the fixed-temperature slope stage, not temperature fitting, model forward, scoring or GPU work. Same seeds and panel as the previous quality study; this is numerical parity. Next: integrate checkpoint reload and verify scoring overhead before considering any submission.
