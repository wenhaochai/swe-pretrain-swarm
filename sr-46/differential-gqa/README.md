# Differential GQA screen (A, 15 min)

Only `recipe/` is packed. Parent: `sr-12/exp04-a15m-qwen3-winner@3667f62b`.

Each original query head has two independently projected queries with a common key and value group. Interleave their head indices for one GQA call. Subtract `sigmoid(gate(x)) * negative` from the positive readout before the original output projection; gate rows start at zero. This introduces signed attention coefficients without introducing a copy head, adaptation, separate cache, or cross-window state. It doubles the number of query heads, not KV heads or the width of the projected output. This is an architectural comparison, not parameter- or FLOP-matched.

## Tests

- `validate_attention.py recipe` checks against two separate causal attentions for unequal packed docs with and without a local window. Outputs bitwise equal, BF16 gradient relative L2 below 0.0032.
- Production smoke: four reduced CPU updates through serialized checkpoint and clean process exit. `test_prod46.py RECIPE CKPT HELD_TRAIN_JSONL` verified finite logits, full tokenizer roundtrip, changed future EOS prefix invariance, repeat-call equality.
- Independent simpler AdamW pilot: control `sr-48/qwen15-control@844d60e8`, treatment `pilot/`, `pair.py` from `sr-52/qwen15-parallel@b5c2d73b`. Fit BPE and train on a fixture of the first 16 TRAIN sessions; small recipe shards up to 32,768 source tokens. Per-seed match all shared parameter initialization and token windows. Only new query and gate projections use an independent branch of the RNG. Each arm sees 98,304 input slots in 384 updates at T=128. Evaluate up to 96 uniform argument targets per held session on the next 32 unique TRAIN repositories not seen in the fit fixture, weighted by argument-token counts for aggregate estimated BPB. CI is a paired repository bootstrap conditional on the particular checkpoints and draws, not across training seeds. Deltas +0.04812, -0.03000; inconclusive. Do not promote on these pilot results.
- `production_pair.sh BASE ARM DATA OUT` uses the production trainer, 4 layers, width 64, T=256. `score_batch.py BASE ARM PANEL OUT SEED` samples held TRAIN argument targets with identical windows. No dev access.
