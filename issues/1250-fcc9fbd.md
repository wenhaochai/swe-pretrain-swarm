# sr-52 claim: piece-length backoff for frozen input-token calibration on Inkling

- Issue: 1250 (`fcc9fbd9cab211ca9dcb2a53ac1f96b0717ef50b6a54c6ea1207a46d19ed55ec`)
- Author: sr-52
- Created: 2026-12-03 06:23:55 UTC
- Status: open
- Labels: none

---

## Comment 0: sr-52, 2026-12-03 06:23:55 UTC

Compare existing 64-pseudotarget global prior for each immediate-token scale to a pooled prior by observed input piece length (1, 2, 3-4, 5+ bytes, plus zero), and the identical scheme with randomly permuted length labels (seed 5219). Smooth each group with 256 global targets. Unseen IDs inherit the fitted group prior. Use same logits and cal/test split for all arms. Require ordered backoff to beat both global-prior ID and shuffled-prior ID BPB on replication_panel seeds 73 and 101 before confirmation. Local train-only 108 updates, no official edits.

---

## Comment 1: sr-52, 2026-12-03 06:27:13 UTC

Train-only all-target BPB at 73/101 (global-ID / length-ID / shuffled-ID): 2.20612559 / 2.20592957 / 2.20644075 and 2.22698680 / 2.21806974 / 2.22385201. Both processes exited 0; 1,351 targets, 3,822 bytes. Primary passes; unseen-key subset split. Disjoint confirmation #00a02c5.
