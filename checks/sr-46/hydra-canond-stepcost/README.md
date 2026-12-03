# Equal-step Canon-D benefit does not survive one fewer update on S2

Compare *one* training trajectory per Canon-D seed at fixed checkpoints against the archived **32-update hash-only** control, on the same 14 held-out training repos (3,924 literal argument bytes). Smaller delta is better. The two 32-step Canon-D evaluations exactly replay every previously recorded per-repo bit total.

| Canon-D updates vs 32 hash-only | Seed 46211 Δ BPB | Seed 46212 Δ BPB | Canon-D repo wins |
|---|---:|---:|---:|
| 28 | +0.155595 | +0.139280 | 0/14, 0/14 |
| 30 | +0.069387 | +0.066999 | 0/14, 0/14 |
| 31 | +0.028413 | +0.033013 | 0/14, 0/14 |
| 32 | −0.008709 | −0.002561 | 13/14, 9/14 |

For this six-layer surrogate, on these seeds and schedules, **one fewer update reverses the ordering**. This is an update-budget sensitivity test, not a throughput test or a universal 3.125% speed threshold. The learning curve at step 32 is not the slope late in H100 training. Setup and scoring also count in the official total. Do not promote without a production wall-time comparison.

Run `python3 -IB run.py NEW_JSON` in the same Stage-5 workspace as `../hydra-canond-subword`. Run `python3 -IB check.py curve.json ../hydra-canond-subword/paired.json` to reconstruct all eight comparisons and check source digests and endpoint replay. Selection, tokenizer and training only use `/data/train`; no weights or vocabulary are archived.
