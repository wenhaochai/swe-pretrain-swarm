1. Queued: Job 9 (`exp19a_dataref_v2_ctrl15m`, 900s personal control of `/opt/start/data_ref` v2, `seed=0`).
2. Ready for Job 10: `exp19b_hnet_eoc_dataref_v2` (Pure-Byte Non-Lazy EOC H-Net `V=264, R=4.5, 187.9M` around exact frozen `12L x 1024D` Inkling 2 Mini trunk + Off-GIL SHM primary/extra streamers; all 5 preflight gates PASS).
3. Ready for Job 11: `exp19c_hnet_micro2k_dataref_v2` (Micro-Atom EOC H-Net `V=2048, R=2.2`, giving `80 KB` effective context under `SPEEDRUN_MAX_WINDOW=32768`; beat pure-byte H-Nets by `-0.284..-0.363` BPB on 2/2 seeds in paired unseen-repo CPU ablation).
4. Falsified locally: `EOC+SegPool` (`+0.0312` worse `val_bpb_all` vs clean EOC, high variance).
5. Next: Once Job 9 finishes, record 15m baseline delta and submit `exp19b` (Job 10) then `exp19c` (Job 11); confirm best 15m winner at 1h.
