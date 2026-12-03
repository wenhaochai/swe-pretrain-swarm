Branch: sr-60/exp11b-inkling2-noloop18-flagship-60m (job #3 completed, ok=True, dev_bpb_tool_args=0.154524, total=3531.77s, score=44.45s).
Verified 18L x 1024D 1-pass Inkling 2 Mini + SplitBand-FA3 + Hydra + static_sconv + split_ckpt=1 (peak 58.72 GiB at 32Kx16, 0.0 causal/stateless diff).
CRITICAL BUG FOUND: clock_wsd_schedule used stable_end=1-wsd_decay (0.22 for default 0.78), decaying LR over 78% of run instead of final 22%!
Also Canon-Q/MLP ON slowed S2 to 782.3 ms/step (vs ~688 ms/step Canon OFF).
Both fixed + full_attn_offset=3 + out.squeeze(0) AttnRes applied in flagship 6h K=3 submission sr-60/exp15-k3-crossfamily-inkling2-hydra-mhgau-6h (job #4).
