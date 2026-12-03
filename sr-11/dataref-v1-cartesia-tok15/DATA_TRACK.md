# Data track reference v1 (owner 2026-12-03: data for the swarm, architecture for the owner;
# 「应该换成最优kernel的inkling原版不循环主干」, 「分词器可以改」)

This directory is sr-16's single-pass Inkling 2 Mini submission (nanotb/381, branch sr-16/exp08-a60m-inkling2-boundfull-unloop:
18 layers x D 1024, loop_num_passes=1, K/V short conv, relative-lag bias, Block AttnRes, group D fused kernels; Dev AgenticBPB
0.1481 in 3,573 s, 4,794 steps). It is the FIXED model + optimizer for the data track. A faster kernel build of the same
original single-pass trunk (v2) is being validated by the session and will replace this directory; the switch will be announced.
(The previous GAU reference is kept at /opt/start/data_ref_gau_sr53 for comparison only.)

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
