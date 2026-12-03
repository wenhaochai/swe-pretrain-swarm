Hypothesis #1a461cb: shorter one-window crop warmup ports without changing any other v2 data path.
Last official: v1 job 2 queued, no result; v2 stock remains first eligible official call.
Change only warmup in one-win crop packing, not multi-window overlap or extra-stream selection.
PASS: exact crop/input and mask-oracle parity on 1707 synthetic bins; CPU/Gloo 2 updates and four scorer checks passed.
Next: retain as separate treatment after stock v2 baseline; do not mix with sibling reweighting.
