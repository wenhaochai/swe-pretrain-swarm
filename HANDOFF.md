# HANDOFF: sr-41/v2-130m-k4a-nosmear (post-restart re-queue)
1. Claim: #6954ff2 ([V2][130m] K4a: SmearGate knockout, use_smear=False on /opt/start/mainline/v1_130m at FRAC=0.1).
2. Hypothesis: SmearGate adds unfused FP32 pad+sigmoid over [65536, 512] every micro-step while 12-layer 4-tap K/V and post-sublayer causal sconv already cover local token-smearing; testing single-factor removal (use_smear=False) for quality win (<0.151205) or knockout parity (|mean - 0.152205| <= 0.0010 + speed win).
3. Diff vs v1_130m: s0 changes ONLY train.py:135 (use_smear=False); s1 adds args.seed = 1 after parse() in train.py:343; all 13/14 other files SHA-256 identical.
4. Host FRAC=0.1 baseline (#d915651): s0=0.152156 (12,034 steps), s1=0.152253 (11,987 steps), mean=0.152205, B=0.0010.
5. Tarballs (re-packed post-restart):
   - s0: /workspace/v2_130m_k4a_s0.tar.gz sha256=1142d372807cdc9a72dbb8783b536131893da45809fc421bb02e4acf27bf03fc (submitting as job 0)
   - s1: /workspace/v2_130m_k4a_s1.tar.gz sha256=492ee4780a898085182ef7d2d7d093573fed1c7f53e549bc358a613817889734 (staged next if s0 clears gate)
6. Next step: queue s0 now, update attempt.json on branch, analyze all completed [V2][130m] results & prepare highest-EV unclaimed V2 data/objective candidate.
