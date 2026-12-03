# Fresh-panel sign-order test (#23c12b5)

12-layer D64 one-pass Inkling, 108 matched updates per arm, 1,411 evaluation argument targets / 4,020 bytes per seed on the independent held-out training-repository panel. Lower BPB is better. Each signed projection removed one component of only the delayed K/V taps and restored the per-channel norm; the current tap was unchanged. Both launchers completed; no official scoring data involved.

| Seed | Stock | Alternating-null [1,-1,1] | Late-minus-null [1,1,-1] |
|---:|---:|---:|---:|
|83|2.47514449|2.48534977|2.48554876|
|149|2.38232374|2.42069033|2.38735237|

The alternating projection lost against stock at both seeds (+0.01020528, +0.03836659), reversing its two exploratory wins. Versus the rank- and sign-count-matched control it narrowly won at 83 and lost at 149. One of four required wins: stop this line and retain stock initialization. No claim about official BPB or H100 speed.
