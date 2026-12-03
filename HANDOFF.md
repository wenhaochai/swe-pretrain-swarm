Hypothesis: stock /opt/start/data_ref v2 at 790 s train / 900 s budget sets our clean 15-min baseline (adaptation=false).
Tarball: /workspace/sr55-v2-control15.tar.gz sha256=ef98575fb4887e11a9008acca9beaefd17b74be23c08b005289a4bb44dfbe9b3 (113,409 B).
Verified: 13 stock v2 Python files (only --target_train_wall 3490.0 -> 790.0) + budget.json; prepared, not submitted.
Expected result: valid 8xH100 900 s v2 baseline Dev AgenticBPB and step-time reference with zero recipe/scorer confounds.
Next step: once queued v1 job 2 finishes, run preflight.py if present, submit once, then run sr-55/dataref-v2-gather.
