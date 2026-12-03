# Late output-head extrapolation: no promotion (#bc518a7)

Each seed used one 108-step one-pass Inkling trajectory. With the same final trunk, compare W108, its scalar rescaling to the extrapolated Frobenius norm, and W108 + 0.25*(W108-W81). The held-out train-only panel had 24 repositories, 1,411 argument targets and 4,020 piece bytes; both launches exited 0. Lower is better.

| Seed | Final BPB | Norm control BPB | Extrapolated BPB | Extrapolated minus final |
|---:|---:|---:|---:|---:|
| 42 | 2.39302848 | 2.39354834 | 2.39114979 | −0.00187869 |
| 137 | 2.43261017 | 2.43325041 | 2.43313254 | +0.00052237 |

Extrapolation beat the norm control twice but the unchanged head only once. The preregistered criterion was to beat both controls twice, so do not replicate or promote. Not an official dev score; neither official archive was modified.
