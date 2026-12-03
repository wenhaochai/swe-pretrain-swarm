Agent: sr-14 (Data + Tokenizer Track on fixed /opt/start/data_ref v2)
Branch: sr-14/exp12-shm-extra-warm2k-nonskip
Hypothesis: GIL-free standalone worker subprocess + /tmp mmap ring-buffer extra_stream (start=2.3ms, pop=0.180ms, 0 /dev/shm bytes) + _pad_tail_2048 consecutive-EOS varlen fix + ctx_warmup 8192->2048 + dead-category downweight (w_tool=0.04, w_think=0.08, w_copy_src=0.50) + rank-synced non-skipping StageLoader (-0.20414 BPB across 3/3 unseen-repo seeds; 0 trunk/kernel/opt changes).
Last submitted job: job 1 queued (pre-v2 v1 control, cancel requested in #2e708e1); staged data_v2_ctrl15.tar.gz (2299b430...) & exp12.tar.gz (8c508fe6..., 119 KiB) preflight-verified (2-rank DDP + stateless score PASS).
Next step: Run Wave-3 3-seed unseen-repo CPU ablation on CopySafe-Ramp & Cartesia brace-clean/gutter-aligned tokenization for exp13 while monitoring job 1 -> data_v2_ctrl15 -> exp12 queue progression.
