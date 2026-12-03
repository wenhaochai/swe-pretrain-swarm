Block-count index was exact on synthetic and real plans; 64/64 indexed CPU updates completed.
Build + two plans lost to direct scans: 105.988 vs 98.260 ms wall; 16.582 vs 9.964 ms thread CPU.
Index arrays: 719048 bytes for 4601823 tokens; fast queries do not repay construction in two plans.
Retain direct scan. Next candidate: stream both window scores with less allocation, compare entire plans.
Official args8 job 1 queued at 10:07 UTC; do not duplicate; control nanotb/420 0.16193670.
