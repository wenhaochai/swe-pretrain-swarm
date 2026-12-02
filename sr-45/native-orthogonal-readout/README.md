# Remove initial input/output row alignment without changing head geometry? (6074c6f)

The native parent initializes its separate embedding and head from the same random matrix with different scales. Only on head initialization, rotate each channel pair `(a,b)` to `(-b,a)`. No new parameters or random draws. The initialized head's full row Gram matrix was exactly unchanged (computed in FP64 from stored BF16); every other model tensor matched exactly. This is one fixed relative orientation, not a test of weight tying or proof about all independent initializations. PMI disabled in both arms.

Each trained on the same 32 TRAIN sessions for 128 updates (262,144 inputs, T1024 then T2048). Tokenizer bytes matched; final control metrics exactly replayed the earlier fit. All 175,118 argument bytes scored across 12 held sessions with distinct repository keys not in these fits. This is the same fixture as native-global-query-scale, not independent confirmation.

| Measure | Aligned | Rotated |
|---|---:|---:|
| Initial mean same-token cosine | 0.999999 | 0.000002 |
| Final mean same-token cosine | 0.105828 | 0.044407 |
| All argument BPB, initialized | 5.112775 | 5.126983 |
| All argument BPB, trained | 3.095941 | 3.124658 |
| First four calls, trained BPB | 2.180963 | 2.177702 |
| Later calls, trained BPB | 3.124625 | 3.154345 |

Rotation improved 9/12 sessions but cost +0.028717 pooled BPB; paired session bootstrap interval [−0.014789,+0.106335] conditional on these fits. One 12,848-byte session cost +0.400516 BPB; omitting it changes the pooled delta to −0.000721. All sessions remain in the primary result. Keep native aligned initialization; rotation missed the preregistered ≥0.01 aggregate improvement threshold. No official Dev or 32K conclusion.
