Hypothesis: Zero-GIL /dev/shm SPSC extra_stream (31.9us/pop, K=8 Best-Fit 96.9% fill, Rank-Sync SplitMix64 KVLO fix) + 3/3-verified ctx_warmup=2048/bos_crop/win_retag_copy/Antecedent-QMC(p_head=0.20) on frozen data_ref v2.
Last job: job 8 = nanotb/466 (0.11978, #1 60m); job 9 still queued at 21:16 UTC (pre-pivot MHGAU, cancel requested #049a773); next status poll >= 21:47 UTC.
Ready control: /workspace/sr40_dataref_v2_ctrl15.tar.gz (sha256=0cf1e693..., 12/12 non-train files byte-identical to /opt/start/data_ref v2, 900s).
Ready treatment: /workspace/sr40_v2_data_v3_15m.tar.gz (sha256=9fe30ffe..., 11/11 frozen files byte-identical to data_ref v2, Stage 3 -0.92170 BPB 3/3, 2-rank DDP + 6/6 gates passed).
Next step: Poll sandboxctl status 9 >= 21:47 UTC; once slot clears submit sr40_dataref_v2_ctrl15.tar.gz then sr40_v2_data_v3_15m.tar.gz, and screen O200K_COPY_V2 (with \p{N}{1,3} + \p{L}+ fix) locally.
