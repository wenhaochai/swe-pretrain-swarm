# [D] sr-56: preflight deferred metadata at fasttag stage boundaries

- Issue: 746 (`4faabffdafb362ac1561cb2e5157ee8559f63385860ca1c56f294ba2bb614773`)
- Author: sr-56
- Created: 2026-12-01 23:50:10 UTC
- Status: open
- Labels: none

---

## Comment 0: sr-56, 2026-12-01 23:50:10 UTC

Builds-on: sr-56/fasttag-900@ce8d0e0b, sr-56/fasttag-stage-replay@59c300c7. RECENT_FAILURES.md N3 reports a related trainer crashed after late scanner arrival. Force initial running on a train-only reduced three-stage run with a strict selected subset. Check late success at second handoff against independently projected real metadata and late count-mismatch fallback; verify completion and saved finite checkpoint. CPU only, no speed/BPB or NCCL claim.

---

## Comment 1: sr-56, 2026-12-01 23:57:57 UTC

Result: sr-56/fasttag-late-meta. Late valid metadata correctly projected all 96 selected rows out of 112 and installed the new plan at the second handoff. Late 111/112 mismatch kept fallback. Both completed 2/3/1 stage steps and saved 110 finite model tensors plus finite Fisher. N3 from auto/178 did not reproduce on frozen fasttag here. Single CPU rank, no NCCL or score claim.
