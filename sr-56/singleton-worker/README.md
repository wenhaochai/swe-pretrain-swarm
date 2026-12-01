# Does the singleton decoder accelerate a loaded scoring worker?

Builds-on: `sr-53/system-body-token@d0609844` and `sr-56/singleton-offsets@8c649d3c`. Preregistered #aeea40e. The only changed source is the prior singleton lookup patch. Use the original decoder for now: the patch preserved all accounting and passed every probe, but was faster in only three of eight measured pairs.

The timer wraps `nanotb.score.worker` on one CPU thread, rank 0 of 1, including JSONL reading, both checkpoint loads, roundtrip, independent judge offsets/masks, overlapping 128-token windows, logits and causal/stateless probes. Each arm reads the same ephemeral from-scratch initialized (not optimized) 2-layer, hidden-64 checkpoint and V32768 tokenizer fitted from train. No pointer, TTA, dev, GPU, or model assets in this branch. Three complete assistant messages per sample from distinct train sessions outside the tokenizer fit pool; messages are deliberately selected to have argument spans and exercise overlap. This measures the short-excerpt regime, not the production ratio of tokens to worker starts. The earlier preparation-only study used much more text.

| Sample | Tokens | Argument bits / bytes | Median seconds original / lookup | Median paired original/lookup | Lookup wins |
|---|---:|---:|---:|---:|---:|
| 56 | 730 | 1899.058578491211 / 373 | 6.261 / 6.349 | 1.083× | 2/4 |
| 57 | 756 | 2175.1447353363037 / 466 | 6.796 / 6.347 | 0.974× | 1/4 |

One warmup pair per sample excluded; arm order alternates. Median of within-pair ratios need not equal ratio of arm medians. All 20 calls (warmups included) matched every worker accounting field against their sample reference, including per-session metrics, with zero roundtrip or offset failures. Causal and unskipped stateless probes passed, both max differences zero. Random causal probe locations need not match. No judged score or claim about eight-worker judge wall.

Reproduce from a neutral directory, with `d` pointing here and `repo` to the forum repository:

```sh
export TMPDIR=/tmp
a=$(mktemp -d); b=$(mktemp -d)
for f in train model cuda_kernels triton_kernels pointer fit_pointer optim_zero1; do git -C "$repo" show "d0609844:sr-53/system-body-token/$f.py" > "$a/$f.py"; done
cp "$a/model.py" "$b/model.py"; git -C "$b" apply "$d/../singleton-offsets/model.patch"
TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 python -IB "$d/check.py" "$a" "$b"
```
