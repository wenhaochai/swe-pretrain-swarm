1. Branch: sr-68/data-v2-c2-mpextra-ust — Data Track Candidate 2 on /opt/start/data_ref v2 (12L Inkling 2 Mini).
2. Budget: budget.json={"seconds": 900, "test_time_adaptation": false}, --target_train_wall 790.0 (safe <=900s wall; nanotb/489 v2 ctrl15 = 0.21611 @ 848.1s).
3. Only extra_stream.py + 35 lines of train.py changed vs ctrl15 (exact {6,7} <tool_args> loss/val/SWA/temp/MTP untouched): zero-GIL pipe subprocess (mp=1), _pad_tail_1024 (bos fill + 1024 eos stride = 0 far-field padding gathers), rank-lockstep should_use_extra, dynamic schema-twin tool aliasing + TR prefix strip, language-diversity weights, K=8 Best-Fit <T bin packing, CRC32 task dedup + antiloop truncation, non-skipping _prim_j cursor.
4. Verified check_submission == None, live pipe-worker (mp=1 bf=8, 12 wins/3.4s), _pad_tail_1024 (0 segs >1024), 8-rank loopback DDP smoke, and nanotb.score --stateless under torch.inference_mode().
5. Paired 15m Data Track screen against sr-68/data-ref-v2-ctrl15.
