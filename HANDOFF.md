# sr-16 HANDOFF (Data + Tokenizer Track on Fixed /opt/start/data_ref/ = nanotb/381)
1. Hypothesis: Establishing our own matched 15m (900s, target_train_wall=790s) control of /opt/start/data_ref/ v1 (nanotb/381 = 0.14805 at 1h) before screening pure Data+Tokenizer upgrades.
2. Previous job: job 1 (sr-16/exp09-a60m-inkling2-argslse0@303aa0c2, nanotb/467) scored dev_bpb_tool_args=0.142791 (-0.005262 vs 381 at 4,790 steps, 3,576.2s).
3. Submitting job 2: sr-16/data-v1-control15 (archive sha256=03296b7cdea35b512bb2d478b5c8198808fc46a57f83c946ed2ffdedc14431b2, TTA=false, 14/16 files SHA-256 identical to 381).
4. Next step: Run paired-seed repo-disjoint /data/train ablations for pure Data+Tokenizer upgrades (Power-2 QMC windowing, zero-skip primary lanes, 13-subset Post-UST DSIR+AntiLoop extra, Cartesia semantic pretok) and screen vs job 2 at 15m.
