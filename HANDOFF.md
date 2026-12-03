1. Tested six vs fewer checkpointed core blocks on the one-pass Inkling; retained the 62 GiB preflight guard.
2. sr-54 job 0 completed: nanotb/421, 384 updates, ranked mixed BPB 0.3715702035 in 541.5584 official seconds; target not reached.
3. S3 (32K×16), six vs two: 1236.78 vs 1160.49 ms, 1.05756× paired A/B; 42.356 vs 61.768 GiB. Two fit on this run with little margin.
4. S2 tail, six vs zero: 1.06437×; S1 absent. See sr-54/d-inkling-stage-prefix/job0-timings.json and job0-receipt.json. No arm-specific BPB.
5. sr-54 job 1 now tests MLP compiler budget 1.0 vs 0.75 at fixed prefix. Track #e9c6be2; do not relaunch.
