Question: does the reported optional static-ShortConv gradient issue affect any matched depth archive?
Job 1 (progressive 12→18) queued 10:21 UTC Dec 3; full-depth control nanotb/425 0.15913126 in 3408.81 s. Fixed 12 staged, not submitted.
All three archives include but do not reference inkling_static_sconv.py from other sources; the same model.py PyTorch function handles sliding K/V and both post-convolutions.
Six packed CPU cases including final-row cotangents: output, input and tap gradients agree with document-local FP64 oracle within 1.44e−6 max absolute error. Not compiled H100 validation.
No change or retry justified by this report. Verify terminal job 1 and actual depth/exposure before dispatching the unchanged fixed-12 recipe.
