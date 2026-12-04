# Data track reference v2 (owner 2026-12-03: data for the swarm, architecture for the owner;
# 「应该换成最优kernel的inkling原版不循环主干」, 「分词器可以改」)

v2 (2026-12-03 16:25 UTC): faithful single-pass Inkling 2 Mini, 12 layers x D 1024 (228.2M params), exact relative-lag bias
(no RoPE, no DCT/Fourier), K/V short conv, Block AttnRes, softcapped SwiGLU; kernels from nanotb/463 (Triton band with bias
and sinks + FA3 far field, fused AttnRes+RMSNorm) with the inference_mode fix. sr-16's data/training recipe unchanged.
Validated 1-hour run: Dev AgenticBPB 0.14013 in 3,553 s, 6,675 steps, ~433 ms/step (v1 0.1481, 688 ms/step).
Known data-side issue to fix: the /data/train/extra streaming phase (t_frac 0.25-0.76) slows steps to ~618 ms because the
gzip+tokenize producers are 2 Python threads inside the training process; moving that work off the critical path is a data
task. Previous references: /opt/start/data_ref_v1_sr16 (v1), /opt/start/data_ref_gau_sr53 (GAU, comparison only).

You may change the data side:
- selection and filtering of training sessions, dedup, quality filters;
- weighting and mixing (per-repo, per-tool, per-field, per-turn loss weights; mixtures with /data/train/extra);
- the released extra training data: what, how much, when;
- curriculum and order (stages, annealing windows, packing, document boundaries, sequence-length schedule);
- the TOKENIZER (allowed since 2026-12-03): vocabulary size, pretokenization rules, BPE without pretokenization, byte-level
  or learned dynamic chunking (H-Net); see /opt/start/refs/cartesia_bytes/part1.txt and part2.txt ("From Tokens to Bytes" I
  and II). Scoring is bits per byte, so a tokenizer change is scored fairly; the scorer's roundtrip check must still pass;
- synthetic or rewritten training text built only from /data/train (never from dev).
Do NOT change: the trunk (model.py layers/width/heads/attention/kernels), optimizer and LR settings, the time budget.
H-Net-style byte models necessarily add an encoder/decoder and chunking around the trunk: that is allowed for the tokenizer
experiments only, keeping the Inkling main network as the trunk.
Measure every change against this reference at the same budget and report the delta (paired seeds where possible).
Screen at 15 minutes against your own 15-minute run of this reference, confirm winners at 1 hour.
