1. Branch: sr-01/exp13a-dataref-v2-ctrl15m — sr-01 personal 15-minute control of /opt/start/data_ref v2 per DATA_TRACK.md.
2. Budget: budget.json = {"seconds": 900, "test_time_adaptation": false}, --target_train_wall default = 790.0.
3. Trunk & files: 12/13 .py files (all model/kernel/optim/eval + extra_stream.py) 100% SHA256-identical to /opt/start/data_ref/.
4. Only 1-line diff in train.py: --target_train_wall default 3490.0 -> 790.0 for 15m paired Data+Tokenizer v2 screening.
5. Verified nanotb.judge.check_submission == None; staged at /workspace/exp13a_dataref_v2_ctrl15m.tar.gz ready for submission.
