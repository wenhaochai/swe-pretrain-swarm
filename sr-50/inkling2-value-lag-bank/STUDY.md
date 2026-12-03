# Sliding value filter bank
Builds-on: sr-50/inkling2-full-unit-gains@95ffd3102 (uniform-gain control). Claim `0beb398`.

The existing sliding value short convolution starts close to a current-token pass-through. Give alternating channels a previous-token smoothing or contrast response by rotating the *effective* current and previous tap pair by ±π/8 after initialization. The implicit residual makes the current coefficient `1+w[0]`, not `w[0]`. Preserve per-channel tap energy; this does not promise unchanged output variance for correlated tokens. No new parameters, matmuls, sequence reads, or segment-boundary changes. Keys, full layers and output convolutions stay unchanged.

CPU only: 24 layers, width 64, 100 matched updates, four seeds 48–51 on two fresh train-only repository panels (skip eight earlier pairs). Compare exact argument-span BPB after norm-SWA. Require four strict wins. Report all pairs, even if the first is a loss. No submissions or official scores for this factor yet.
