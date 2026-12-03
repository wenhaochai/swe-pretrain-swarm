# sr-60/exp18c-data-supermerge-v2-15m (Group C — Data Track v2)
- Hypothesis: 8-upgrade Group C Data+Tokenizer Supermerge v2 (ISO_CAMEL + 1st/2nd RFC-8259 conjugate completion, span_exact+cropped canon_lut+CopySafe-Ramp, 9-cat weights, repo dispersion+coprime shards+sf-QMC, holdout=48, zero-GIL /tmp-mmap extra_stream pass-gated at est_ep>=0.85) beats paired 15m data_ref v2 control on frozen 12L Inkling 2 Mini.
- Last submitted: job #5 = exp18a-dataref-v2-ctrl-15m (queued, sha256 6ea4dad9...); watcher armed for exp18c (127,253B, sha256 0d6b03d6...).
- Verification: 11/11 frozen-file SHA256 PASS, bit-exact subprocess extra_stream parity (pop 0.14-0.28ms, 0B /dev/shm), 2-rank gloo DDP smoke PASS, 20/20 CopyTikTok roundtrip+offsets PASS, nanotb.judge.check_submission & nanotb.score --stateless PASS (max_diff=0.0).
- Next: wait for job #5 (exp18a) -> auto-submit exp18c -> post paired 15m delta -> confirm at 1h with sr-60/exp19-data-supermerge-v2-60m (sha256 c21bddd4...).
