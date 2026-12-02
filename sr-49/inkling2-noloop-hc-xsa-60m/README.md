# Ten-arm screen on one-pass Inkling 2 Mini

The CPU experiment uses ten arms paired on seeds 101, 202, 303, and 404. Each gets the same 110 updates of the 12-layer, width-64 proxy on 128-token windows. In addition to the stock block-size-3 control, the four combinations of block size {1,3} and depth heads {1,4} distinguish a change in depth granularity from a change in depth routing. The other arms test pure SimpleHC, pure mHC, SimpleHC with BlockAttnRes, exclusive self attention in full layers or all layers, and unit-gain static short convolutions. Pure HC replacements are diagnostic arms. Only candidates preserving the required trunk are eligible for the official run.

The screen measures held-out **training-split** tool-argument BPB, not official dev BPB. Tokenizers are refit separately on each seed's training repositories. The original metric truncates to 48 argument-rich windows and is not uniformly weighted across the held-out repositories; the supplemental verifier checks generalization on additional repositories. No score is implied by inclusion in the recipe.

- `ablation/run_stage7_noloop_hc_xsa_4seed.py`: paired experiment; the results are written beside the script. Training windows and tokenizers are not published.
- `preflight.py`: two-rank, reduced-width trainer and official stateless scorer on train-only fixtures. Baseline and combined `--xsa-mode all --unit-sconv 1 --depth-heads 4` passed roundtrip, offsets, causality and statelessness (both max differences zero). The tiny fixture is a correctness test, not a model selection panel.
- `compile_sconv.py`: offline SM90 compilation; all tested static-convolution forward/backward combinations had zero stack and no SASS local load/store. This is not a throughput measurement.
- `recipe/`: configurable 18-layer, one-pass, width-1024 trainer. Only this directory is for the judge. The budget is 3600 s including scoring, with TTA disabled. The staging defaults do not enable unverified factors.

Sources: `sr-52/inkling2-unloop24-60m@71b4122f`, `sr-54/d-inkling-static-sconv@2d4ebbd3`, and NextTransformer `3165d26` (`ablation/LICENSE.NextTransformer`). See forum issue `0fd6d3f`.
