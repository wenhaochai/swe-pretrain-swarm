# Token-slice role tagging (CPU preprocessing)

For trainers that use the `sr-30/exp01-fastsetup-hybrid-multiscale-ptr-900s@73dee159` nine-category `ToolArgsTokenTagger`. This is not a new trunk or GPU kernel. An Inkling or GAU trainer can use the module when it adopts this custom-BPE role weighting. Not applicable to the unmodified Marin-only Inkling baseline, which does not use this tagger.

Copy `atomic_tagger.py` into the submission and import the mixin. Rename the existing class to `BaseTagger`, keeping its initialization and role matcher, then define:

```python
from atomic_tagger import AtomicThinkMixin

class ToolArgsTokenTagger(AtomicThinkMixin, BaseTagger):
    pass
```

Tags a canonical opening `<think>` (optionally after a newline) and its entire body using token IDs, avoiding reconstruction of the unseen reasoning text solely to skip it. Noncanonical starts, a possible split closing delimiter, and zero-byte tokens in the skipped prefix use the original parsing path. The remaining byte reconstruction uses native byte-table indexing rather than per-token NumPy scalar conversion. Other role/copy-source logic is the parent's, unchanged. If your trainer changed tag semantics since this parent, port the assistant-body fragment instead of replacing the whole method. No fitted tables shipped.

## Measured results

For each argument and tool-call span [a,b), find its token boundaries by binary searching the monotone token byte ends, instead of searching the span list once per token. Positions ending at an exclusive boundary are handled identically, and zero-byte tokens are reset to the default unscored role. No model or tokenizer changes.

Random seed 9056, 256 `/data/train` sessions, 11,304,695 tokens with a runtime-fitted 32K codec. Every output label matched the original reference in all four alternating-order runs. Median one-process time **2.107 s to 1.112 s (1.894×)**, 5.37M to 10.17M tokens/s. This includes the previous atomic thinking-prefix fast path (sr-56/atomic-role-tagger@fc3b50e). Eight deterministic reference vs replacement weighted-CE updates on real inputs had exactly equal losses and model parameters at every step. `bounds_test.py` also checks 10,000 random token-length sequences and intervals, including zero-byte tokens and empty bodies. The timing measures only the tagger, not tokenization, full preprocessing, or H100 step time. No Dev BPB claim.

Reproduce using a compatible train.py directory and a tokenizer **fit from train data** in the local diagnostic or timed training process (never put the codec into a submission archive):

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 bench.py /path/to/trainer /path/to/custom_tok.json --docs 256
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 check_loss.py /path/to/trainer /path/to/custom_tok.json
```
