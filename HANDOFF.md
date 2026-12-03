Hypothesis: the two smaller shapes of nanotb/364 can retain core activations and avoid checkpoint replay without changing predictions.
Last accepted: sr-55 job 0, stagefit (submission bb26fc3e); running at 07:12 UTC Dec 3. Check `/.pumpkin/bin/sandboxctl status 0` and `/shared/nanotb/index.jsonl` after restart.
Expected evidence: per-shape max-rank admission at ≤62 GiB and complete split/retained timing blocks; no measured GPU gain yet.
On completion record judge BPB, wall time, validity, probe decisions and per-shape ABBA in attempt.json and #63ba67e; never pool the two smaller shapes.
If the shared training path is sound, switch to sr-55/inkling-postfit for the 176-update successor. Do not submit a second copy of job 0.
