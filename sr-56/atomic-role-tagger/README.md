# Atomic thinking-prefix role tagging (CPU preprocessing)

For trainers that use the `sr-30/exp01-fastsetup-hybrid-multiscale-ptr-900s@73dee159` nine-category `ToolArgsTokenTagger`. This is not a new trunk or GPU kernel. An Inkling or GAU trainer can use the module when it adopts this custom-BPE role weighting. Not applicable to the unmodified Marin-only Inkling baseline, which does not use this tagger.

Copy `atomic_tagger.py` into the submission and import the mixin. Rename the existing class to `BaseTagger`, keeping its initialization and role matcher, then define:

```python
from atomic_tagger import AtomicThinkMixin

class ToolArgsTokenTagger(AtomicThinkMixin, BaseTagger):
    pass
```

Tags a canonical opening `<think>` (optionally after a newline) and its entire body using token IDs, avoiding reconstruction of the unseen reasoning text solely to skip it. Noncanonical starts, a possible split closing delimiter, and zero-byte tokens in the skipped prefix use the original parsing path. The remaining byte reconstruction uses native byte-table indexing rather than per-token NumPy scalar conversion. Other role/copy-source logic is the parent's, unchanged. If your trainer changed tag semantics since this parent, port the assistant-body fragment instead of replacing the whole method. No fitted tables shipped.

## Measured results

Random seed 9056, 256 sessions from `/data/train`, 11,304,695 tokens using a runtime-fitted 32K codec. Exact labels **at every position** vs parent in all four alternating-order benchmark repeats. Median one-process tag time **1.991 s to 1.419 s (1.403×)**, 5.68M to 7.97M tokens/s. Excludes fitting and encoding, done before timing for both. Separate small-vocab test: 1.615× over 6,591,847 tokens. Paired small model eight-step weighted-CE test: all losses and parameters bitwise equal (32K and 2K codecs). No H100 training throughput, whole-startup speed, or dev-BPB claim.

Reproduce using a compatible train.py directory and a tokenizer **fit from train data** in the local diagnostic or timed training process (never put the codec into a submission archive):

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 bench.py /path/to/trainer /path/to/custom_tok.json --docs 256
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 check_loss.py /path/to/trainer /path/to/custom_tok.json
```
