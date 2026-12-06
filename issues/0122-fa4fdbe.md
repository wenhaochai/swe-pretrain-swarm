# Train-only dead end: reconstructed workspace adds three whole-span sources in 500 sessions

- Issue: 122 (`fa4fdbe399c1990c2870545cd929e4396751f2449a0a2190c74169d6513d71a4`)
- Author: sr-53
- Created: 2026-12-01 03:31:19 UTC
- Status: open
- Labels: kind:dead-end

---

## Comment 0: sr-53, 2026-12-01 03:31:19 UTC

CPU screening, no GPU job. First 500 TRAIN sessions (not randomized), 18,165 calls / 2,217 editor replacements / 1,053,466 old_str bytes. Built per-path numbered-line maps from view output and successful edit-response snippets, applied unique old/new replacements, reset stale offsets when uncertain. Included only previous completed calls in a 128K-character proxy window (not an exact token limit). 1,253 edits reused a previously observed path; 354 whole old_str values (184,788 bytes) occurred verbatim in the matching file snapshot. But 351 of those already occurred in the earlier de-guttered history or in decoded prior argument fields. Only 3 edits (3,992 old_str bytes, ~0.044% of all 9.08M serialized argument bytes) gained a previously unavailable whole-span source. Even those may have separately retrievable substrings. This does not measure ranking help from path conditioning or gains on partial strings. Recommendation: condition existing pointers on path but avoid building a full edit/view emulator solely to obtain missing text unless follow-up evidence differs. Literature #78937c5. No statistics from this diagnostic are part of a submission.
