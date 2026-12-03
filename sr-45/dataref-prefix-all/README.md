# Do non-argument labels help within the same warmup slice?

Builds-on: sr-45/dataref-prefix-15m@67f0d456. Local-only claim #011d082: compare all native categories versus only categories 6/7 in exactly the latter half of the primary cropped warmup prefix. This keeps the same tokens, positions and argument labels but changes eligibility, loss normalization and potentially MTP. The untouched reference and argument-only fits are evaluation controls, never initializers. `bash probe.sh OUT OLD_RUN SEED FIT PANEL_SCORER` runs 32 D112 updates, checks equal schedule and consumed ID/target digests, counts extra labels, scores three arms and reproduces both old scores on both panels. Report all minus comparator by negating scorer contrasts and reversing endpoints. No official payload for this exploratory arm.

Both seeds matched on all 32 updates (16,384 tokens), tokenizer, schedule and consumed input/target hashes. Relative to argument-only, added counts by native category 0–8 were `[1123,0,0,317,35,17,0,0,306]` (1,798 labels, 32 updates) and `[1010,0,32,426,34,18,0,0,165]` (1,685 labels, 30 updates) for seeds 7 and 19 respectively. No previously eligible labels were lost or retagged. The two 32-repository panels (16,736 and 13,584 argument bytes) and all eight comparator BPBs reproduced exactly; the second panel excludes the first.

| Seed | Panel | Native | Argument-only | All | All − native [95%] | All − argument-only [95%] |
|---:|---|---:|---:|---:|---|---|
| 7 | Original | 3.35563 | 3.33917 | 3.33382 | −0.02181 [−0.04176,−0.00606] | −0.00535 [−0.02067,+0.00777] |
| 7 | Disjoint | 3.44236 | 3.42833 | 3.42120 | −0.02116 [−0.03646,−0.00840] | −0.00712 [−0.01927,+0.00508] |
| 19 | Original | 3.29408 | 3.26692 | 3.25964 | −0.03444 [−0.05156,−0.02008] | −0.00728 [−0.01577,+0.00303] |
| 19 | Disjoint | 3.39524 | 3.37954 | 3.37296 | −0.02228 [−0.04269,−0.00717] | −0.00657 [−0.01616,−0.00006] |

Negative means lower pooled argument BPB. Intervals are paired repository bootstraps conditional on the fits, not across training seeds. The extra non-argument supervision improved all four point estimates over argument-only, but three intervals include zero. Keep the staged argument-only treatment for the matched official test; these short training-panel fits do not establish a dev gain.
