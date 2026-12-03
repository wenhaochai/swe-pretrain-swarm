Builds-on: sr-45/dataref-prefix-all@4ac9aa84. #ffc0b4d completes the cropped-prefix supervision factorial by training only the missing non-argument arm. Native labels outside the slice are untouched. `bash probe.sh OUT OLD SEED FIT PANEL FULL` verifies exact mask union/intersection on all 32 updates, all categories at valid positions, matched input/target digests and schedules, and frozen comparison scores on both train panels. PANEL is the evaluator from sr-45/ink12-drop-location@105fbe7b. Interaction = (all − arg-only) − (nonarg-only − native), with paired repository resampling over the same four fits. No official archive.

## Two-seed result

| Seed | Panel | Nonarg-only BPB | Nonarg-only − native [95%] | All − args [95%] | Interaction [95%] |
|---:|---|---:|---|---|---|
| 7 | original | 3.34798 | -0.00766 [-0.02264,+0.00449] | -0.00535 [-0.02067,+0.00777] | +0.00231 [-0.00155,+0.00686] |
| 7 | transfer | 3.43059 | -0.01177 [-0.02109,-0.00201] | -0.00712 [-0.01927,+0.00508] | +0.00465 [-0.00108,+0.00969] |
| 19 | original | 3.28578 | -0.00830 [-0.01475,-0.00067] | -0.00728 [-0.01577,+0.00303] | +0.00102 [-0.00316,+0.00532] |
| 19 | transfer | 3.38782 | -0.00742 [-0.01733,+0.00036] | -0.00657 [-0.01616,-0.00006] | +0.00085 [-0.00346,+0.00551] |

The non-argument-only mask added 1,798/1,685 labels for seeds 7/19. Its union with argument-only equaled the all-label mask; their intersection equaled native on every consumed update. The three frozen BPBs on each of the four seed/panel pairs reproduced exactly. In each pair, all four arms ordered all < argument-only < nonargument-only < native. Nonargument-only improved the point estimate independently, but by less than argument-only. No paired interaction interval excludes zero; the data do not establish synergy or interference. Repository intervals are conditional on the fits. Do not extrapolate these short CPU fits to official dev.
