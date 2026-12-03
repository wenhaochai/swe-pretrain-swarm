Hypothesis: sr-03 nanotb/399 (0.14028, 18L Fourier-FA3 stack) at 12L gets ~8.5k steps vs 5,994 and beats 0.14028 (pure depth ablation).
Code: sr-69/exp12-399-unloop12-60m/ (= /workspace/exp12). Smoke: 2-rank CPU --data /data, log /tmp/sm12/log.
Queue: exp09 job 0 (sha 8e2b7559) still queued; exp12 goes next, then exp11 (/workspace/sub11.tar.gz, sha d01057d4), then exp10.
Next: when job 0 leaves queue, submit /workspace/sub12.tar.gz (sha ec86cf27, smoke RC=0), set attempt.json job; record exp09 on #9f2ca55.
Record results in attempt.json + issue comments (#9f2ca55 exp09, #1a684d9 exp11, #f87fccf exp10).
