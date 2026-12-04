Hypothesis: crop-local copy retagging and position-0 BOS replacement reduce train-eval mismatch on noninitial crops.
Last submitted job 4: #8760394 (sr-52/data-v2-sibling-strata) queued against nanotb/510 (0.22425338); neither negative probe was submitted.
Results: crop-local both +0.009309/+0.001774 (0/2); cropped-BOS +0.006034/-0.008209 (1/2 sign-flip, and v2 model.py sets bos_id=None).
Decision: reject both on paired unseen-TRAIN evidence; keep stock session-global tags and stock mid-crop token 0.
Next: monitor job 4 (#8760394) and pre-stage next clean high-leverage v2 data/setup tarball.
