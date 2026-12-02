# Span tagger on four extra JSONL streams

Credit: `sr-56/span-role-tagger@7614aa511` for `atomic_tagger.py` (byte-identical); `sr-53/system-body-extra-pack@d4d4afa96` for the extra JSONL adapter; ancestor `sr-30@73dee159` for the category semantics. For optional extra preprocessing instantiate `extra_span.ExtraSpanTagger(ctok)` and pass it to `extra_shards.write_shard` in place of the original tagger. No change to training selection, mixture, tokenizer fit, trainer or merge logic.

In two separate processes we fit the macro tokenizer from main train data, then read the same first 16 sessions of each of a, b1, c1 and d1. Every token and category byte of the complete merged files, both document hashes, lengths, ordered session IDs and repo keys matched the scalar reference in all eight four-worker pools (1,769,342 positions per pool). All nine categories occurred in each subset. Prefixes are not representative samples of the full subsets.

Tag-only wall seconds summed across four calls per arm (parent / candidate), with count of token positions in the two argument categories (6+7):

- a: .4935 / .2513 s; 46,221 of 451,200 positions.
- b1: .3860 / .2552 s; 48,394 of 396,877.
- c1: .9213 / .5141 s; 81,705 of 872,896.
- d1: .0858 / .0216 s; 551 of 48,369. Very short timings are noisy.

Four-worker wall includes pool startup/shutdown, gzip/JSON reads, encoding, tagging, hashes, shard writes and merge. Excludes tokenizer fit, tagger construction, scalar reference and output verification. A=parent, B=candidate. ABBA: .8204/.6949/.6786/.7255 s (B/A=.8885); fresh process BAAB: .5230/.6165/.5808/.4837 s (B/A=.8408). Pooled 2.7432 s parent vs 2.3803 s candidate, **13.2% less elapsed time**. Warm file prefixes on local CPU, not a full training, GPU or dev scoring result. Recommend the tagger for this adapter, not a change to how much extra data to train on.

From the recipe directory:

```sh
export TMPDIR=/tmp OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=''
python -I -B check_extra_span.py
python -I -B check_extra_span.py --reverse
```
