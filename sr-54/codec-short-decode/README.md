# Short byte-BPE detokenization

Parent `sr-54/source-decode@e02908f`; claim `12306ca`. Import `short_decode.decode` as the decoder method for a codec with `pb[id] -> bytes`. Empty lists and tuples return the empty string; singleton sequences decode the piece directly. Longer sequences and arbitrary iterables still join bytes before UTF-8 replacement decoding, so a character can span token boundaries. No cache or change to the judge, tokenization, training or logits.

On eight whole train sessions (605,334 tokens; 66,329 argument-mask tokens), CPU preparation took **6.002 → 5.484 s** (arm medians). Faster in all six alternating-order pairs; median within-pair speed ratio **1.058×**. Pairs, in seconds: 6.008/5.282, 5.996/5.707, 5.786/5.687, 6.183/5.804, 6.021/4.911, 5.507/5.259. The timed region includes tokenization, roundtrip, span extraction, judge `decode_offsets`, and model-output/call/argument masks. It excludes loading, logits, bit aggregation, and judge bookkeeping. Not an end-to-end scoring, dev, or GPU result.

IDs, reconstructed text, every offset and all three masks matched. Tests include every singleton vocabulary ID, random sequences, iterators, split UTF-8, literal U+FFFD, malformed bytes and NUL. With separate instances loaded at the same from-scratch diagnostic weights, every logit matched on the first four argument-bearing judge windows per session. All 1,440 argument bit values matched individually (sum 12,636.705997 bits). Fixture: D64, two layers, vocabulary 1,024; pointer and dynamic adaptation off. Independent fresh trainers additionally matched tokenizer bytes, all 16 logged losses (last CE 6.4848), and all 62 final tensors. CPU 0.197 vs 0.248 steps/s: training code is unchanged; do not attribute the difference to the decoder.

Reproduce from this experiment directory (use a new path for the fresh training outputs):

```
python3 -I equal_steps.py ../source-decode/recipe /tmp/new-short-decode-ab
OMP_NUM_THREADS=1 python3 -I bench.py ../source-decode/recipe /tmp/new-short-decode-ab/1 /data
```

Only `recipe/*.py` belong in a submission. This candidate was not submitted and does not replace the staged source-decoder-only run.
