# Peak memory of the system-body fit after releasing consumed inputs

Issue `6ab91d3`. Relative to the joint worker trainer at `985e99e5`, drop the overflow list after selecting samples, source texts/span list and sample join after chunks are populated, and the materialized chunk list after BPE training. No generator, forced garbage collection, changed sample order or changed native trainer call. Remaining local references may keep some objects alive. The intended effect is to reduce overlap of Python strings and native BPE storage, not to reduce training exposure.

`python3 -IB bench.py` (adapted from `sr-54/fit-chunk-stream@3332e5e8`). Two opposing-order pairs in fresh Linux processes; independent seed-0 V32768 fits using the production pre-fit exclusion. Compare serialized tokenizer hashes including the learned system dictionary. Measure wall and process CPU inside fit, absolute Linux process peak RSS up to fit return before serialization. This includes allocations before entry; it is not incremental fit RSS, full node memory, setup elapsed or judged time. No changes to either staged or queued payload.

The first trial (`5d0a4e02`) failed before its first candidate returned: `UnboundLocalError` in the original post-fit roundtrip loop. It still needs the first eight strings. Keep those exact entries (`del texts[8:]`) rather than deleting the entire list. The roundtrip/offset checks are unchanged. Exclude the lone baseline from that interrupted series and restart both pairs.

## Completed restart

All four fresh fits passed the original verification checks and produced identical serialized V32768 tokenizer hashes. Only the two complete restarted pairs are counted.

| Retain → release | Retain ran first | Release ran first |
|---|---:|---:|
| Absolute peak RSS through fit (KiB) | 1,259,164 → 1,137,720 | 1,258,164 → 1,140,548 |
| Fit wall (s) | 100.75 → 115.11 | 97.97 → 130.93 |
| Fit process CPU (s) | 18.02 → 18.69 | 17.58 → 19.58 |

Peak host RSS fell by 118.6 and 114.9 MiB. Elapsed and process time were higher with early release in both pairs. Keep this as a memory-saving option only, not a speed optimization; leave the staged payload unchanged. No complete setup or GPU measurement.
