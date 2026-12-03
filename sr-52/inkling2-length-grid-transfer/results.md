# Grid-length transfer (#a4127a7): 8/8 control wins, mean criterion failed

At each of four fixed 108-update scratch fits, the production grid temperature with a fitted candidate-length slope beat both grid-only and same-grid shuffled-length controls. It did **not** meet the preregistered transfer gate: mean signed degradation versus continuous temperature + length was **+0.001353035 BPB** (limit +0.001). The worst degradation, **+0.00422238 BPB** at seed 149, passed the +0.005 limit.

All scores are held-out TRAIN argument BPB (lower is better). The last column is grid + length minus continuous + length, using the logged difference before score rounding. The mean weights all four seeds equally.

| Seed | TRAIN panel | Grid inverse temp. | Grid only | Grid + shuffled length | Grid + length | Continuous + length | Signed difference |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 57 | replication | 0.85 | 2.19407187 | 2.19423361 | 2.17985991 | 2.18100247 | -0.00114255 |
| 163 | replication | 0.90 | 2.20469897 | 2.20495614 | 2.18994123 | 2.18808412 | +0.00185711 |
| 83 | independent | 0.85 | 2.40596557 | 2.40589259 | 2.39564412 | 2.39516892 | +0.00047520 |
| 149 | independent | 0.90 | 2.34869216 | 2.34815876 | 2.33394481 | 2.32972243 | +0.00422238 |

Calibration used only the calibration repositories. All four arms scored the same held-out targets within each seed: 1,351 targets (3,822 bytes) on the replication panel and 1,411 (4,020 bytes) on the independent panel. All four continuous scores reproduced the prior records within 1e-7 BPB. These are the same two research panels and fits, not a fresh replication, GPU timing, or official dev result.

Do not promote the grid calibration on this evidence. Macro-only job 1 errored and produced no official comparison. The next work is the owner's data track, starting with the untreated 15-minute v1 reference control (#965ce61).
