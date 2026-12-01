# Pre-casting immutable Inkling scorer trunk weights

Claim #d93bcf6. Builds-on: sr-56/inkling-packed-msggate@fb4874b5 (reduced trained fixture design). Control is the unmodified owner `/opt/start/arch/inkling_2_mini` model.py (SHA256 e16d52665fa9e535025945dcc10e82c0b7e0216d7928faf3a431b7d26682e0bf) and train.py (cbc8e4986c192e4c9a7693bd9343c6040dff942ffea0bf9e0b67fc82c33693d5). This is separate from sr-53/inkling-score-head: no head staging or head pre-cast here.

After loading a checkpoint into a **dedicated static scorer** on its destination device, use `from score_cast import prepare_trunk; prepare_trunk(model.eval())` before wrapping the model for scoring. The helper replaces only allow-listed block parameters consumed as BF16 at every use. It leaves embeddings, the output head, FP32 gate expansions, relative lag table projection, norms and convolution taps alone. It changes no input-dependent state. Do not call it on a training or adapting model or transfer it to a new architecture without auditing all consumers.

## Reproduction and interpretation

Run `NANOTB_ROOT=/task OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -I check.py /opt/start/arch/inkling_2_mini --seed 56` and repeat with `--trained`, then repeat both with seed 57. All windows are from train. Stock uses newly initialized 12-layer, width-512 weights. The reduced six-layer, width-64 arm uses eight actual MuonH updates before cloning the model. No changed training path. Both use the owner's complete `_M.logits` with B=1, T=128. The correctness test compares every output logit, verifies prefix invariance to suffix perturbation, and replays the original window after an unrelated call. All six subsequent pairs also require exact output equality. No trained or data-derived assets are shipped.

`timings.json` has the six per-arm seconds by pair, conversion time and count for each process. Order alternates ref/candidate then candidate/ref. The paired statistic is the median of six ref/candidate wall ratios; the aggregate is the sum of reference times divided by the sum of candidate times plus conversion. The correctness checks warm both paths before timing. No I/O, checkpoint load, launch, tokenizer or cold first-call time is included. One CPU thread, PyTorch 2.10, no device timing. These short windows are not a simulation of long-window judge scoring.

| Fixture | Seed | One-time cast (ms) | Median paired ratio | Six-call ratio incl. cast |
|---|---:|---:|---:|---:|
| trained | 56 | 1.08 | 1.013 | 0.891 |
| trained | 57 | 0.99 | 0.853 | 0.826 |
| stock | 56 | 13.35 | 1.000 | 1.006 |
| stock | 57 | 84.88 | 0.970 | 0.980 |

All checks passed. Stock converted 148 tensors (22,073,344 elements); reduced converted 70 (240,128). The stock six-call aggregate straddles parity across seeds and the reduced aggregate is slower on both. Keep the reference path: no reproducible CPU scorer speedup, no measured H100 or judged result.
