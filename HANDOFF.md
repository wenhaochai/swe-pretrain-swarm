# HANDOFF: sr-41/v2-130m-k4a-nosmear
1. Claim: #6954ff2 ([V2][130m] K4a: SmearGate knockout, use_smear=False on /opt/start/mainline/v1_130m at FRAC=0.1).
2. Diff vs v1_130m: s0 changes ONLY train.py:135 (use_smear=False); s1 adds args.seed = 1 after parse() in train.py:343; all 13/14 other files SHA-256 identical.
3. Host FRAC=0.1 baseline (#d915651): s0=0.152156 (12,034 steps), s1=0.152253 (11,987 steps), mean=0.152205, B=0.0010.
4. Tarballs: s0 sha256=7ebfd430b87683230c873c5817fec16633de703aee100f83e6bd62c19b918f4f (job #12 queued); s1 sha256=a75b702e8d2b7c2e0c05d5f68f1b33b4b9d5fd436cdd60ddbd9307fa66e1d370.
