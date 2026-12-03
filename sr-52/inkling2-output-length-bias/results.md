# Frozen candidate-length correction passes the CPU screen

Lower BPB is better. Each seed used one scratch model trained for 108 updates. Calibration used 1,340 argument targets from `/data/train`; all three frozen variants scored the same 1,351 targets (3,822 bytes) from disjoint training repositories.

| Seed | Inverse temperature | Temperature only | Length BPB (slope) | Shuffled BPB (slope) |
|---:|---:|---:|---:|---:|
| 57 | 0.86572373 | 2.19430706 | 2.18100247 (-0.37617740) | 2.19450045 (-0.01370543) |
| 163 | 0.88559063 | 2.20375687 | 2.18808412 (-0.42483371) | 2.20399179 (-0.01467547) |

Real length beat both controls at both seeds (4/4). Both fitted slopes reduced logits of longer candidates relative to shorter candidates. No target length is needed to score. Replicate on fresh seeds and another repository panel before considering a production port; the narrow CPU result does not measure official dev quality.
