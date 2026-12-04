Hypothesis: Selective padding-tail g_tot_buf clearing in optim_zero1.py skips 643.6 MB/rank/step redundant memset vs v2 control job 5 (0.221347 in 847.47s).
Tarballs: smoke /workspace/sr53-ink-v2-clear15-smoke.tar.gz (b4d62cc07970889717a6a19ea42c7278d061278bb209887dbde676cad69775d4), scored /workspace/sr53-ink-v2-clear15.tar.gz (47fdecefc1c85ecca8c82b52588a9dfcc784546d16c2c37f795b33563b7eb93d).
Expected result: Rule-10 smoke job 6 ok=True (~240s, 0.0 diff math), then scored 900s run with lower opt ms and >=1232 steps (<0.22135 dev_bpb_tool_args).
Verification: 2-rank Gloo 9L+12L exact parity passed; static/dynamic preflight + grad_modes 0.0 + local scorer passed; job 6 accepted 03:19:27Z.
Next step: monitor queued smoke job 6, then immediately submit pre-packed scored /workspace/sr53-ink-v2-clear15.tar.gz on smoke ok=True.
