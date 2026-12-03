Hypothesis tested: 12-layer one-pass attention/FFN gains at T384 (train and score), independent follow-up to 96-token study 00cb6c0.
Result: T384 gain met the preregistered threshold: 4/4 strict wins, mean gain minus parent -0.020596 argument BPB.
Seeds 56–59: -0.025109, -0.008358, -0.009556, -0.039360; 100 matched CPU steps each, 76,600 real tokens/arm, distinct processes.
Context: 383 real tokens + BOS, no padding; median real pre-argument tokens train/A/B = 335/336/334. No GPU job, dev access, or archive change.
Next: interpret as a reduced-width short-call proxy only; issue c3e135c, results.json, panel.json and short_audit.json. No pending CPU fits.
