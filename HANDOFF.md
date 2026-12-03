The +0.25 short-piece boost improved pooled unweighted argument bits per literal byte in both matched CPU pairs: 51862, 3.118459 → 3.116335; 51863, 3.160790 → 3.159537; mean Δ −0.001688.
Support passed: 4,279 argument targets / 15,197 raw argument bytes in 28 of 32 fresh held repos; 128 disjoint fresh train repos; 192 updates / 24,576 input tokens per arm and seed.
Equal-repo mean Δ was +0.000507 (12/28 improved) and −0.000407 (16/28); removing the largest absolute bit contributor per seed leaves pooled Δ −0.000666 and −0.000878. Not a consistent repo-level win.
Preregistered 9ef1f08754 on c1d9c87fee; tests/sr-50/data-shortboost-proxy/{PROTOCOL.md,screen.py,results.json} and sr-50/data-shortboost-proxy/attempt.json contain replay, per-repo deltas, audits and attribution.
Short-target NLL gains outweighed wide-target losses in this tiny train-only proxy; no production or launch claim. No dev, judge, GPU changes, submission or sync.
