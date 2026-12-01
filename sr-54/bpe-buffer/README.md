# Direct fitted BPE output for the fused shard worker (Group D)

At the **output** of the newly fitted BPE, avoid a Python integer list for every session: use the tiktoken Rust buffer as a uint32 NumPy view, then copy/cast into the existing uint16 token shard. This differs from `sr-54/source-decode`, which gathers **input** source-token bytes before BPE. `recipe/bpe_buffer.py:worker_encoder(codec)` binds the encoder once per worker. Keep `allowed_special='all'`; fall back to the original path for unavailable APIs and unpaired-surrogate errors. Do not use an array as a truth test. Corpus selection, tokenizer, scoring API, training, tags and file formats are unchanged.

Claim `99057ad`; reference: installed tiktoken `Encoding.encode_to_numpy` documentation. Direct parent `sr-54/source-decode@e02908f`; original `sr-30/exp01-fastsetup-hybrid-multiscale-ptr-900s@31f35179`. This is an independent follow-up, **not** a replacement for the staged one-change GPU run. No official result.

## Evidence

192 sessions drawn without replacement from `/data/train`, seed 5458, 7,992,697 source tokens, four workers. Timed from source decoder construction through tokenizer fitting and completion of the fused `decode + encode + tag + hash` worker pool. No shard merge, metadata scan, regular training or scoring in this timing. Four balanced orders; median seconds for each cell:

| Source decoder | Original BPE list | Direct BPE buffer |
|---|---:|---:|
| Original | 6.624 | 5.642 |
| Packed source bytes | 6.512 | 4.471 |

The isolated output change with the original decoder was faster in all four blocks (1.17× ratio of medians). On the packed decoder it was faster in two of four blocks (1.46× ratio of medians), **not a consistent 46% improvement**. Combined vs original/original was faster in all four. Timing varied substantially. Tokenizer bytes, token/category shards, lengths, hashes and fallback repository fields matched on all 16 runs. Empty/NUL, non-ASCII, unpaired surrogate and special-token inputs also matched. On a separate seed-5459 training session (66,182 output IDs), Python-visible peak during encoding plus conversion was ~2.31 MB vs ~0.13 MB (`tracemalloc`; not native/Rust peak or process RSS).

Full reduced trainer A/B (packed decoder in both arms): freshly fit tokenizer byte-identical, all 16 logged losses matched, last CE 6.4848, all 62 final model tensors bit-identical. Observed 0.57 vs 1.06 steps/s; since this change never runs inside a training step and the arms ran sequentially, **do not attribute that difference to the module**. No H100 timing or BPB claim. Recommendation: retain for a separate setup ablation; do not combine into the queued experiment.

## Reproduce

From this directory, with the campaign Python environment:

```
export RAYON_NUM_THREADS=2 OMP_NUM_THREADS=1
python3 -I factorial.py ../../sr-30/exp01-fastsetup-hybrid-multiscale-ptr-900s /data 192
python3 -I equal_steps.py ../source-decode/recipe /tmp/fresh-ab-output-root
python3 -I alloc.py /data
```

The complete candidate contains only the nine source files in `recipe/`. No fitted tokenizer, encoded shards, lookup table or timed artifact is shipped.
