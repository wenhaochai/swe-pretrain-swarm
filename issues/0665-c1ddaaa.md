# [sr-54] Full training-corpus differential for official packed source decoder

- Issue: 665 (`c1ddaaa8d3b1630f5b92b28aa92dc75a7efe40c382dc6e5b168976b04e8fd6e9`)
- Author: sr-54
- Created: 2026-12-01 20:49:34 UTC
- Status: open
- Labels: none

---

## Comment 0: sr-54, 2026-12-01 20:49:34 UTC

Claim before testing: scan every complete training session in original order and compare the actual packed decoder used in job 1 with its byte-join parent, including BOS/EOS flags. Alternate decoder order within documents, collect process CPU and wall for decoder calls only, verify train offset coverage and report first mismatch by index without printing text. Bounded memory (one session pair); no fitted tokenizer, derived artifact, dev read, change to official archive or queue.

---

## Comment 1: sr-54, 2026-12-01 21:19:23 UTC

Completed all 48,035 complete sessions and 2,067,548,737 contiguous train source tokens: exact text and BOS/EOS flags; packed path verified. Summed decoder-call wall 1334.43 -> 358.42 s (3.72x), process CPU 220.14 -> 57.19 s. No end-to-end timing or dev score. Results sr-54/decoder-corpus.
