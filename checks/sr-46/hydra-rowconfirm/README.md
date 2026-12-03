# More rows at fixed width on new training repositories

The 6144×160 source reduced argument BPB compared with 4096×160 on both fresh seeds: 3.19041 → 3.15446 (15/16 repos) and 3.07576 → 3.06246 (10/16). The paired mean change was −0.02463 BPB. Both use a 5,120-weight projection; table parameters grow from 653,440 to 981,120. The larger cell fits the production guard but the test does not hold parameter count fixed or establish speed, mechanism, or production BPB.

48 fit and 16 test training repositories with no repository or exact text in the first 1,600 main-training rows (512 distinct earlier repo keys). One complete session per repo, 384 fit and 128 test windows; judge spans parsed before sampling. Both arms score identical 9,059 literal argument bytes. Models and optimization match the six-layer byte harness in `../hydra-micro`, with new paired seeds 46111/46112. The row range is only for this research split, never production filtering. Only train data, no official scoring.

Run `python3 -I -B run.py NEW_JSON` in the same trusted workspace layout as the original micro harness. `paired.json` contains pooled and per-repo bits, geometry, source digests and the final disjointness/completion markers.
