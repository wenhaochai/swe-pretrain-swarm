# Integrated trainer fit and judge reload passed on CPU

One scratch 24-layer D32 update on synthetic train data. `train.py` verified four reserved documents, fit on 912 argument targets and serialized scale 0.5 and slope -0.00025632605 without fixture injection. Fitting used 19.193044 clock seconds. Judge reload matched explicit dense correction to max absolute error 1.01e-7 and identity config matched the uncorrected wrapper. The scorer counted 93 probe argument bytes; offsets, roundtrip, causality and statelessness passed (max differences zero).

Two Gloo ranks, one without rows: grid scale 0.75 and grouped slope -0.40370263 matched the dense reference within the test tolerance. Insufficient targets and NaN inputs took the identity fallback. CPU BF16 readout fixture max absolute difference 0.016554 vs the explicit correction (threshold 0.04). Six alternating-order CPU calls per arm at B2/T40: median raw 798.140 ms, corrected 799.511 ms. Synthetic, not a quality or H100 cost estimate. No official submission.

Next: quantify grid vs continuous temperature on the existing train-held research panels at fixed weights, and measure realistic reserved calibration support/cost before proposing an official test.
