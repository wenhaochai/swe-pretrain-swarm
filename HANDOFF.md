Hypothesis: sampling a later holdout window by tagged argument bytes will lower exhaustive-loss estimation error versus uniform tail-window sampling.
Job 1 (progressive 12→18) queued 09:45 UTC Dec 3; matched control nanotb/425 tool-argument BPB 0.15913126 in 3408.81 s. No second dispatch.
Use same 48 held TRAIN sessions as c035b2882, smoothed unigram fitted on 64 disjoint sessions. First window fixed; evaluate one drawn nonempty tail window, estimate total loss by inverse inclusion probability over a known full-byte denominator.
Measured: first-two signed error −0.025998 BPB; byte-proportional tail RMSE 0.024862 vs uniform 0.222276, 78 evaluated windows each. Small advantage vs deterministic prefix absolute error on this panel only.
No neural checkpoint-ranking evidence; keep matched depth archives unchanged. Verify terminal job 1 before submitting original fixed-12.
