# Static post-training output prior (unsubmitted)

Compare against `sr-46/inkling2-hydra-sysmacro-60m@8b500a6e`, not against an apparent job number. Both use the same model, optimizer and tokenizer recipe. This branch adds only the post-training prior and the code to fit, calibrate, save and apply it. The prepared system-macro comparison remains next in the official queue. Neither candidate has an official score.

* Fit: add-one-smoothed log argument-token frequency minus log all-token frequency on complete, optimizer-eligible training documents, excluding holdout IDs. The count pass visits at most 4,194,304 tokens. An all-category-6 fallback document contributes only background counts.
* Calibrate: after choosing the final/SWA checkpoint and destroying the distributed process group, rank zero tests strengths 0, .125, .25, .5, and 1 using shared forward passes and judge-selected next-token targets. At most four internal validation documents, two nonempty windows each; documents beyond size caps are skipped. Empty calibration or a missed deadline produces no correction. This is a limited early-window calibration, not an unbiased estimate of the full panel. Wall time on production GPUs is unmeasured.
* Score: a positive-strength checkpoint stores a pre-scaled FP32 vocabulary vector. The scorer applies it to **every** logit row and uses no labels, test-time adaptation or session-dependent state. Neither the vector nor its counts ship in the archive. A zero-strength checkpoint does not add a vector.

## Evidence

Sixteen CPU unit tests passed. A two-rank, four-step fixture run trained on short argument-bearing sessions made from training data, selected strength .25 on 164 internal calibration targets, and passed the judge checks recorded in `smoke.json`. The first version skipped complete documents without a trailing EOS and silently selected zero; a regression test now covers this input. The smoke score is not a measurement of production BPB. Separate mini-model accuracy/tradeoff data: `sr-46/frozen-argprior-screen@5d133730`.

From the worktree root run `PYTHONPATH="$PWD/sr-46/inkling2-hydra-frozenprior-60m:/task" OMP_NUM_THREADS=1 python3 -m unittest discover -s checks/sr-46/inkling2-hydra-frozenprior-60m` on this trusted experiment. The submission archive has the twelve source/config files only (exclude `attempt.json`, tests and this directory).
