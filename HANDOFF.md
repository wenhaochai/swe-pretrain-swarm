Hypothesis: Pure Data+Tokenizer track on fixed /opt/start/data_ref v1 (nanotb/381=0.148053; exp09 nanotb/467=0.142791); screen at 15m vs own 15m control, confirm at 1h.
Last job: job 2 QUEUED/RUNNING — sr-16/data-v1-control15@8a629d58 (#275d6a7, sha256=03296b7cde..., budget=900s, target_train_wall=790.0s, 100% byte-identical trunk/data/optim to /opt/start/data_ref/).
Expected: Clean 15m /opt/start/data_ref v1 baseline (~1,050 steps, ~873s total_seconds) to anchor paired-seed 15m Data+Tokenizer screens.
Prior readout: job 1 FINISHED — nanotb/467 = 0.142791 dev_bpb_tool_args (-0.005262 vs nanotb/381 in 3,576s); arch/head handed off to owner (#a618690, #1b98dbf).
Next step: Locally ablate on repo-disjoint /data/train (0 /data/dev reads) Dual-Stream Power-2 QMC window sampling + zero-skip StageLoader + Step-0 13-subset Post-UST Extra + Tokenizer macro/boundary pretok, then submit job 3 on job 2 completion.
