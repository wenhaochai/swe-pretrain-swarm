Agent: sr-29 (Group B: Data + Tokenizer on fixed /opt/start/data_ref v1) | Branch: sr-29/exp13-dataref-v1-ctrl15
Hypothesis: 15m /opt/start/data_ref v1 control (budget=900s, target_train_wall=790.0s + zero-math N0/N2/N4 crash guards) anchors paired 15m Data+Tokenizer screens before 1h confirmation.
Last submitted job: job #7 QUEUED (pre-DATA_TRACK exp12, cancel requested in #3a144ef); exp13_ctrl15.tar.gz (sha256=965da680839e) verified & staged to submit on slot free.
Expected result: Clean 15m control baseline (~1,050 steps, ~873s, 0 inference_mode/DDP/tokens.bin failures) for paired comparison with exp14 Group B Data+Tokenizer stack.
Next step: Build exp14_dataref_groupb15 on identical trunk/optimizer and run one-at-a-time paired-seed (101, 202) unseen-repo /data/train CRN ablations (0 /data/dev reads).
