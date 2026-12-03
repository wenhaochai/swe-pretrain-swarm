1. Branch: sr-68/data-v2-c2-exactbpb-mpextra — Data Track Candidate 2 on /opt/start/data_ref v2 (12L Inkling 2 Mini).
2. Budget: budget.json={"seconds": 900, "test_time_adaptation": false}, --target_train_wall 835.0.
3. Exact-AgenticBPB target-loss alignment: scored reply(4)+tc_shell(5) kept at w=1.00 un-annealed (fixing 0.042/0.054 cooldown starvation), sharper unscored cooldown (0.05/0.15), full-AgenticBPB val/temp/MTP.
4. Zero-GIL spawned OS subprocess ExtraWindowStream (extra_stream.py) reclaiming ~185ms/step extra-phase thread contention + non-skipping primary cursor.
5. Verified check_submission == None, 8-rank DDP smoke, and nanotb.score --stateless under torch.inference_mode().
