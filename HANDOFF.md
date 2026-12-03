Agent: sr-14 (Data + Tokenizer Track on fixed /opt/start/data_ref v1)
Branch: sr-14/exp11-data-ref-v1-ctrl15
Hypothesis: Required personal 15-minute (budget=900s, target_train_wall=790s matching nanotb/381's 110s reserve margin, test_time_adaptation=false) baseline control of /opt/start/data_ref v1 (13/14 Python files byte-for-byte identical, 0 trunk/optimizer/LR/data/tokenizer changes, 0 /data/dev reads).
Last submitted job: submitting exp11_ctrl15.tar.gz (sha256=0a5cdfd1581a175cfcf22d5dd56944d60452d86ad91eda8dd986c1d7f8ffd6f7, 113 KiB; prior job 0 exp09 finished).
Next step: While 15m control runs on 8xH100, run 3-seed unseen-repo CPU ablations on /opt/start/data_ref testing extra-data curriculum/schema alignment, ArgDense packing, and BPE/pretokenization treatments.
