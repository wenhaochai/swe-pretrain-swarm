# Does moving dropout from readout to input help?

Builds-on: sr-45/ink12-readout-drop@334323fc (#cc8b0a2). D112 block3/96, two seeds. New arm has 5% inverted elementwise dropout before the token embedding RMSNorm, zero at readout. Teacher-forced MTP inputs use detached unmasked embedding weights as before. Control arms: no dropout, or 5% on the final hidden only. All three models score in eval mode. Compare placement and require a gain against native before recommending a change.

`bash probe.sh SEED FIT NATIVE_EXPORT NEW_OUTPUT PRIOR_READOUT_REPORT_DIR` fits one model and scores the three together in order input/native/readout. Thus subtract each reported contrast from zero and reverse interval endpoints to report input minus comparator. Each paired bootstrap resamples repositories, not training fits.
