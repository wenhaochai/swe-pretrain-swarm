1. Branch: sr-68/data-v2-c1-fast-argqmc-ramp — Data Track Candidate 1 on /opt/start/data_ref v2 (12L Inkling 2 Mini).
2. Budget: budget.json={"seconds": 900, "test_time_adaptation": false}, --target_train_wall 790.0 (safe <=900s wall matching nanotb/475).
3. Only train.py changed vs data_ref_v2_ctrl15: HT pre-retok thinning, Weyl QMC arg-windowing, smooth ramp [128,4096), win-scoped copy, non-skipping cursor.
4. Verified check_submission == None, 8-rank DDP smoke, and nanotb.score --stateless under torch.inference_mode().
5. Paired 15m Data Track screen against sr-68/data-ref-v2-ctrl15.
