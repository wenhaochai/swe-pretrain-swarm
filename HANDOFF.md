1. Best 60m record: nanotb/466 (0.11978, 3571.8s, tta=false, K=1 MHGAU+ResBias[V]); queued pre-pivot job 9 cancel requested in #049a773.
2. Pivoted 100% to Data + Tokenizer Track (/opt/start/data_ref/ v1 = sr-16 nanotb/381, 18L x 1024D single-pass Inkling 2 Mini).
3. Ready-to-submit 15m personal control: sr40_dataref_v1_ctrl15/ (sha256: 98a18e45...ade4101, target_train_wall=790s, torch.inference_mode()-safe).
4. Next: submit 15m control when job 9 clears (>=15:32 UTC), then run paired 15m screens for Tokenizer (boundary/stem/vocab/BPE-NP) and Data (Alpha-Rename/prefix-ramp/UST).
5. All local CPU ablations strictly /data/train-only (0 /data/dev reads, <=4 vCPUs); X-series calibration addendum pending in #049a773.
