Hypothesis: sr-06 nanotb/447 (0.13763, Wide-12L D=1536) + pre-SwiGLU Canon-D (399/439 component) beats 0.13763 (single-factor).
Code: sr-69/exp13-447-canond-60m/ (= /workspace/exp13). CPU identity test passes; 2-rank CPU smoke running (/tmp/sm13/log).
In flight: exp12 = job 1 (sha ec86cf27, 399 at 12L), queued since 08:59 UTC 12-03. exp09 done 0.14871.
Next: when job 1 finishes, record it on #dca8fc0 and submit exp13 (then exp11 /workspace/sub11.tar.gz).
Risk: Canon-D adds ~7 GB activations/GPU on 447's uncheckpointed 32K x 1 per-rank step; watch [warmup S*] peak_alloc.
