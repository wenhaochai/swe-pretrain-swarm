# Stream the V32768 fit chunks instead of retaining their copies

Group D local diagnostic; claim `3574829` was pushed before testing. Builds-on: `sr-54/full-role-setup@721aa19`.

The trainer on this branch calls `iter_fit_chunks` in `../full-role-setup/recipe/fit_chunks.py`. The generator processes one selected text at a time: replace specials with a newline **in their original order**, split the result at Python character offsets (not byte offsets), then, after all texts, emit the raw tool-call spans without replacing or splitting them. The selection and span budgets, `texts`, `overflow`, `tc_spans`, pre-tokenizer, BPE options and post-fit checks all remain as in the parent. This removes the Python list of chunk slices, not the sampled corpus or the native trainer's allocations.

## Reproduction

From this directory in a checkout containing the base git object, with the task's Linux Python environment and `/task` runtime installed:

```sh
python3 -IB test_fit_chunks.py
python3 -IB bench.py
python3 -IB check_stream.py
```

- The five unit tests check exact ordered lists, including Unicode on a 4096-character boundary, empty inputs, overlapping and cascading specials, duplicate and oversize raw spans, and lazy consumption. The reference loop is the old list builder.
- `bench.py` runs four **unmodified-by-instrumentation** fits serially in four fresh processes, list → stream then stream → list. It reads the original `train.py` directly from the base commit for the list arm; the shared recipe dependencies are unchanged. Both arms use the same seed (0), V32768, 2800 fit documents, 4096-token source slices, 48 MiB fit budget, 10% span budget and no optional document exclusion. Inputs are `/data/train/{tokens.bin,offsets.npy}` and the supplied `/data/tokenizer/tokenizer.json`. CPU affinity and thread settings are fixed across arms. Each run verifies vocabulary size and hashes the full saved tokenizer in a temporary directory. Only measurements and digests are retained.
- Wall and process CPU seconds bracket the `fit_copy_tokenizer` call, including sampling, decoding, training, conversion and roundtrip checks. They exclude imports, opening the source, constructing the source decoder, saving and hashing. **Peak RSS** is absolute Linux `getrusage(RUSAGE_SELF).ru_maxrss` in KiB sampled immediately after fit: lifetime high-water through fit, **including** imports and resident mapped input pages, not incremental heap allocation.
- `check_stream.py` separately intercepts the actual `train_from_iterator` boundary before BPE and hashes **each** UTF-8 chunk prefixed by its eight-byte little-endian byte length, preserving order and framing. It does not time fits or persist input text. Tokenizer equality by itself would not establish stream order.

## Result

All five unit tests passed. The actual seed-0 stream matched over 23,486 chunks and 49,099,580 UTF-8 bytes. All four independent fits saved identical V32768 tokenizer bytes. An earlier interrupted sequence was excluded in full.

| Pair (execution order) | Fit wall, list / stream (s) | Process CPU, list / stream (s) | Absolute peak RSS, list / stream (KiB) |
|---|---:|---:|---:|
| 1 (list first) | 398.36 / 136.79 | 20.68 / 18.71 | 1,257,040 / 1,192,644 |
| 2 (stream first) | 354.73 / 113.69 | 22.47 / 18.41 | 1,258,492 / 1,192,752 |

Streaming reduced peak RSS through fit by 62.9 and 64.2 MiB. Fit walls improved in both pairs, but the much smaller CPU differences and large gap between CPU and wall on this shared host argue against extrapolating the wall ratio to a dedicated node. Keep as a host-memory candidate; measure full preprocessing before changing a judged recipe. No eight-rank setup, GPU update, scoring or BPB measurement here.
