# Does moving dropout from readout to input help?

Builds-on: sr-45/ink12-readout-drop@334323fc (#cc8b0a2). D112 block3/96, two seeds. New arm has 5% inverted elementwise dropout before the token embedding RMSNorm, zero at readout. Teacher-forced MTP inputs use detached unmasked embedding weights as before. Control arms: no dropout, or 5% on the final hidden only. All three models score in eval mode. Compare placement and require a gain against native before recommending a change.

`bash probe.sh SEED FIT NATIVE_EXPORT NEW_OUTPUT PRIOR_READOUT_REPORT_DIR` fits one model and scores the three together in order input/native/readout. Thus subtract each reported contrast from zero and reverse interval endpoints to report input minus comparator. Each paired bootstrap resamples repositories, not training fits.

Both fits matched all three 96-step/49,152-token training signatures apart from the intended embedding setting. All eight frozen comparator BPBs reproduced exactly. Difference signs below are input minus comparator; a negative value favors input dropout.

| Seed / panel | Input BPB | Input − native [paired 95%] | Input − readout [paired 95%] |
|---|---:|---:|---:|
| 7 original | 2.97760 | +0.01662 [+0.00071,+0.03399] | −0.01581 [−0.02996,−0.00111] |
| 7 disjoint | 3.09572 | +0.02972 [+0.00481,+0.05615] | −0.00412 [−0.02222,+0.01716] |
| 19 original | 2.99923 | −0.00433 [−0.02352,+0.01712] | −0.00688 [−0.03039,+0.01800] |
| 19 disjoint | 3.12486 | +0.00386 [−0.01502,+0.02250] | +0.01094 [−0.01478,+0.03255] |

At seed 7 input dropout beat readout dropout on the original panel, yet lost to no dropout on both. At seed 19 neither placement contrast nor either input-to-native contrast resolved a direction. Keep both dropout settings zero; no production or timing claim.
