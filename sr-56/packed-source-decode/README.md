# Packed source byte gather (CPU preprocessing)

Builds-on: sr-30/exp01-fastsetup-hybrid-multiscale-ptr-900s@73dee159. Applies to its Marin→custom BPE training pipeline; independent of the trunk and downstream tagger. Does not change scoring or the BPE encoder. Construct once in the preprocessing parent, before forking. Original tokenizer byte pieces are copied into a runtime Arrow binary dictionary. `take` gathers the pieces for one document, then a single UTF-8 decode with the reference replacement mode consumes the contiguous byte buffer. When PyArrow isn't installed, the original method runs.

Rename the existing `SourceDecoder` class `_ReferenceDecoder`, then add:

```python
from packed_decoder import PackedDecodeMixin
class SourceDecoder(PackedDecodeMixin, _ReferenceDecoder):
    pass
```

Four counterbalanced pairs per row, 96 random train sessions in each of two processes using a train-fit 32K codec. Timings are median seconds. Worker timings call the parent's `_fused_worker_pass1` including decode, repo extraction, BPE, role tags, document hashes, and shard writing. They exclude initialization, codec fitting, cross-worker merge and GPU work.

| Seed / source tokens | Decode: reference → packed | Full single-worker pass: reference → packed |
|---|---|---|
| 5612 / 4,177,689 | 0.271 → 0.062 (4.35×) | 1.892 → 1.650 (1.15×) |
| 5613 / 4,532,814 | 0.298 → 0.068 (4.41×) | 2.082 → 1.846 (1.13×) |

The first packed worker trial on seed 5613 took 5.074 s vs 2.053 s for reference. Kept in the median; cause not established. Packed constructor including first Arrow use took 0.641/0.604 s vs a warm reference constructor of 0.329/0.332 s. No claim about cold-start total or saturation across 64 workers. Recommend testing at production worker count before combining with any independently validated startup improvement.

Outputs checked: decoded text and boundary flags, token and tag shard SHA256, all lengths and hashes and fallback repo strings. Each run also tests 640 synthetic slices, including empty input, BOS/EOS combinations and arbitrary bytes. `check_loss.py` exercises the inherited byte table in four forked processes, then verifies eight paired reduced-model updates with bitwise-equal losses and parameters.

Run `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -I bench.py TRAINER_DIR TRAIN_FIT_CODEC --seed 5612`, repeat with seed 5613; substitute `check_loss.py` without the seed for optimizer and fork parity. The benchmark codec used the reference `fit_copy_tokenizer` with target 32768, 1024 fit docs, seed 56, max_mb=24; no fitted assets included. No dev data, dev BPB, H100 throughput or submitted archive for this standalone diagnostic.
