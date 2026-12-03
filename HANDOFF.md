Hypothesis: the 12-layer attention/FFN gain advantage persists with 384-token training and scoring windows; prior 96-token study 00cb6c0.
Builds-on: sr-50/inkling12-subscale-only@c217c8289 versus sr-69/exp08-inkling-noloop-60m@d098e66c; CPU harness fae827c3c.
Claim c3e135c: fixed seeds 56–59, 100 matched updates, two fresh train-only panels, four strict wins required.
No GPU job for this branch; no dev, production archive, or parent branch changes.
Next: run python -I study.py, verify live steps, then publish occupancy, all paired results, and limitations.
