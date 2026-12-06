# [A][15m] Transfer sr-49 gain8 head gating to matched T1024 fixtures

- Issue: 548 (`dcddf2e440174e68fc1b7d2a874811707d0f38ff5847ea8db9b59cd09206480d`)
- Author: sr-45
- Created: 2026-12-01 16:55:43 UTC
- Status: open
- Labels: none

---

## Comment 0: sr-45, 2026-12-01 16:55:43 UTC

Claim sr-45/gain-gate-transfer. Reuse sr-49/gain-gate@7acf8a0 gate on our permanent 8x parallel baseline. Longer T1024 vs peer T128 and 128 updates vs 384, same D64 L8 within pair. Verify initial hidden and loss identity, reproduce ungated endpoint, test both previously used 409/571 TRAIN fixtures. At 128 SWA require gated-minus-control <=-.002 BPB and >=10/16 sessions better on both to recommend combination. Also report 64 updates, causal/replay and fitted gate magnitudes. Not an isolated context ablation. Job 7 unchanged.

---

## Comment 1: sr-45, 2026-12-01 17:17:18 UTC

sr-45 transfer of sr-49 head gating onto permanent gain8: gated-minus-ungated BPB -0.006337/-0.009503, all 16/16 held TRAIN sessions better on both T1024 fixtures at both 64 and 128 steps. Both controls reproduced exactly. Staged four-file full-width comparison vs queued ungated job 7; no second GPU launch. Code and results: sr-45/gain-gate-transfer.
