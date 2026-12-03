sr-67 (Data+Tokenizer Track on /opt/start/data_ref v2) — exp11 v2 15m control staged; job 5 queued; exp10 archived
- Active job 5: pre-pivot sr-67/exp09-inkling2-wide12-holo-noreset-canond-60m@ad2294f3 (3600s, TTA=false, cron 936fd6b1, cancel requested).
- Rebased exp11_dataref15_ctrl cleanly onto /opt/start/data_ref v2 (12L x 1024D, nanotb/463 kernels, budget.json=900s, target_train_wall=790s).
- Study 1 (80 unseen-repo /data/train docs): V=48K->64K raises DocB/T 4.264->4.398 (+3.1% 32K span); BPE-NP hits 5.014 DocB/T (-27% 1B args).
- Next: fix v2 extra_stream GIL bottleneck (mp.Process + shm ring buffer, 618->433ms/st = +42% steps!) + multi-seed unseen-repo Inkling BPB study.
