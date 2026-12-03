1. Branch: sr-68/data-ref-v2-ctrl15 — 15m personal baseline of /opt/start/data_ref v2 (12L unlooped Inkling 2 Mini).
2. Budget: budget.json={"seconds": 900, "test_time_adaptation": false}, --target_train_wall 790.0 (safe <=900s wall matching nanotb/475).
3. Zero math/trunk/optimizer changes vs /opt/start/data_ref v2 (+ 2-line is_inference() guard on model.py:1381-1382).
4. Verified check_submission == None, 8-rank DDP smoke, and nanotb.score --stateless under torch.inference_mode().
5. Paired 15m control for sr-68 Data Track candidates (Candidate 1 & Candidate 2 on v2).
