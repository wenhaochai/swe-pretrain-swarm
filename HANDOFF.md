Branch: sr-35/data-ref-15m-tok (based on /opt/start/data_ref/ single-pass 18Lx1024D Inkling 2 Mini, nanotb/381).
Task: 14:15 UTC assigned Tokenizer Experiments (sr-33/34/35) — 15m screening (budget=900s, target_train_wall=790s) of BPE-NP, cross-space/punct, SuperBPE-ISO, code-aware splits, and vocab size sweep on fixed data_ref trunk.
Fixes: #b8484a3 torch.inference_mode() crash guards in inkling_split_band.py + save_for_backward/version guards (zero math change); verified 2-rank DDP + all 6 --tok_mode modes end-to-end with 0.0e+00 stateless/causal diff under inference_mode().
Next: Running matched-compute repo-disjoint CPU micro-LM ablation across all 6 tokenizer families + vocab sizes while pre-pivot job 12 drains; will submit 15m ref_iso control then top treatments once GPU slot opens.
Files: 7/15 identical to /opt/start/data_ref, 6/15 inference_mode guards only, train.py (+--tok_mode, target_train_wall=790s) + budget.json (900s).
