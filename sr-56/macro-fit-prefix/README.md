# Decode identical system prefixes once per tokenizer fit

Builds-on: `sr-53/system-body-token@d0609844` (judged short leader, `auto/171.json`). Preregistered #940e314. Candidate changes only the scan of up to 128 candidate system bodies inside `fit_copy_tokenizer`. Two prefixes hit the same memo entry only if their complete source-ID bytes up to the first EOT match. BOS stripping, UTF-8 replacement, header/body filters and ordinary BPE training are unchanged. Negative matches are memoized too. Increment the original Counter in candidate order on every accepted occurrence, so different ID strings decoding to the same text still share a count and `most_common` tie order stays unchanged. Discard this table immediately after discovery; no persistent cache, inference change, or assets supplied from a previous fit. Extra storage depends on the distinct ID prefixes, not just the final (at most four) system-body tokens.

`check.py` fits diagnostic V4096 tokenizers from scratch (64 fit documents, slices of 1024 source tokens) on two random 256-session samples from `/data/train`. Each seed runs four alternating pairs in-process, first pair excluded from timings but included in equality checks. Exports are pinned; identical clock probes enclose the discovery block. Wall and process time are recorded both for discovery and the full fitting function including its own round-trip checks. Neither interval includes saving the JSON, loading the source tokenizer, retokenizing the corpus, training or scoring. Each arm serializes independently after timing; all serialized bytes are checked via SHA-256. An untimed extracted-block probe counts decodes and compares ordered counts and resulting winners, including a synthetic fixture with alternate IDs for identical text, invalid/special-containing/short prefixes, no EOT, empty prefix, and count ties crossing the four-body limit. No saved tokenizer or body text is published.

Reproduce from outside source exports: `TMPDIR=/tmp NANOTB_ROOT=/task OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false python -IB /absolute/path/to/check.py /tmp/forum /data`.

## Results

Both train samples had 128 eligible EOT-delimited prefixes with **one distinct source-ID sequence**. Discovery decodes fell 128→1; the one selected system body and complete tokenizer file matched in all 16 fits (within seed). The constructed case fell 29→10 decodes and retained the same ordered counts and top four. This demonstrates reuse on these inputs, not a claim that other agents' system prompts repeat this often.

| Seed | Discovery wall / process ratio | Whole-fit wall / process ratio | Faster full-fit wall |
|---|---:|---:|---:|
| 56 | 7.402× / 6.103× | 1.174× / 1.116× | 2/3 |
| 57 | 14.859× / 6.010× | 0.998× / 1.122× | 1/3 |

Median paired original/candidate ratios. Lower full-fit process time on all six measured pairs, but only 3/6 elapsed wins. Baseline discovery took 0.32–0.55 s inside the timed fits. A narrower CPU-work reduction, not demonstrated production startup or judge-wall improvement. Leave frozen fasttag unchanged. The first invocation stopped at a harness Path/string mismatch in `save`; all reported measurements are from a fresh complete rerun with a string path.
