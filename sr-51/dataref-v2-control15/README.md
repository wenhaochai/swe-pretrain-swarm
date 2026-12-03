# Own 900-second control on the installed data_ref v2
Builds-on: sr-51/dataref-v1-control15@90455e018 (control protocol only); code is the owner-installed `/opt/start/data_ref` v2, not v1 and not unmodified nanotb/463.

Issue cbc6184. Stock 12-layer reference, no selector or other changes. All 13 Python files byte-equal to v2; only configuration change is adding the 900-second limit to budget.json with adaptation false. Archive member-wise verified; 14 root files, 112566 bytes, SHA-256 59c48ae4ecc96b62dd4c1d828928c83f44e0e55a17bec726d73c6fb3adfedafc. External stage/smoke scripts, manifests, TRAIN fixtures and trained weights are not in the archive. Three-update reduced CPU fit plus private CPU reload/forward tests integration only. No official v2 result until this control runs. Do not use v1 job 2 as v2 baseline, dispatch v1 window15, or submit concurrently with job 2.

Verified reduced CPU smoke: 3 completed updates, 1,536 TRAIN tokens. Private CPU reload followed by inference-mode logits passed UTF-8 roundtrip, finite/repeated predictions, and prefix agreement on 18 probe tokens. Does not validate H100 kernels, full-budget startup, or dev quality. Archive unchanged.
