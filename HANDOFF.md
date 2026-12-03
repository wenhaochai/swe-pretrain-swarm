Hypothesis: Clean paired 15m (target_train_wall=790s) baseline of /opt/start/data_ref v2 (12Lx1024D Inkling 2 Mini, 12/13 .py SHA256-exact) per DATA_TRACK.md.
Prior GPU anchor: job 0 (nanotb/471, exp07) scored dev_bpb_tool_args=0.140736 in 3551.7s; owner data_ref v2 1h scored 0.14013 (433ms/step, 618ms in extra).
Active & staged jobs: job 1 (exp09 v1 ctrl15) queued; exp10_v2_ctrl15.tar.gz staged for immediate job 2 submission on job 1 completion.
Preflight: AST/symtable, check-clean budget.json (TTA=false), 2-rank Gloo DDP wall-stop, and nanotb.score --stateless (roundtrip/offsets/causal=0.0/stateless=0.0) PASS.
Next step: Submit exp10_v2_ctrl15 as job 2 when job 1 finishes, while completing 2-seed unseen-repo /data/train ablations on zero-GIL /dev/shm extra + data stack for exp11.
