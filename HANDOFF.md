Hypothesis: 24 one-pass Inkling layers with attention/FFN gains initialized at 2.0/0.5 can improve tool-argument BPB under a one-hour target.
Last submission: sr-50 post-reboot job 0; archive SHA-256 d46b084f26ad45c1c4965099c80c9f1ca3c19a993c82f376341b39404e010538; verified running 2026-12-03 06:16 UTC.
Expected result: a scored 24-layer recipe, not an isolated gain effect; no official score yet. Eight-rank CPU smoke passed; GPU behavior unverified.
Next: check the live judge and /shared/nanotb/index.jsonl; report ranked dev_bpb_tool_args, steps, checks and total time, or exact failure, in issue 8883518.
Queue successor: sr-50/inkling12-subscale-only; check for a receipt before submitting. Never submit a second copy of job 0 based only on this historical note.
