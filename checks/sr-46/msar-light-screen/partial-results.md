# Partial MSAR light screen: 6 of 16 arm results

Held-out `/data/train` tool-argument BPB, not official dev. Each observed arm used its seed's shared schedule and the same S2 panel of 14 held-out repositories, 3,924 argument bytes. Per-arm BPB was independently recomputed from repository nats divided by `log(2) * 3924`; per-repository token and byte counts matched across arms. The timed CPU process stopped before the planned screen completed.

| S2 seed | H0 | Raw only | K4 only | Full MSAR |
|---|---:|---:|---:|---:|
| 42 | 2.29536 | 2.27840 | 2.22534 | 2.19267 |
| 43 | — | 2.29084 | — | 2.12145 |

No S3 cell completed. All three available control reruns (full at both seeds and H0 at 42) exactly reproduce the archived control BPBs. At seed 42, K4 improves on H0 by 0.07002 BPB, versus 0.10269 for full MSAR. At seed 43 raw-only is worse than the archived H0 by 0.08141 BPB (H0 was not rerun at this seed). No reduced arm qualifies under the original four-comparison promotion rule. CPU wall times from this unpruned screen do not estimate GPU throughput.
