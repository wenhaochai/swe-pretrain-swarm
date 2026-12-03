# Two-window selection on data_ref v2
Builds-on: sr-51/dataref-v2-control15@35ba91c4c and sr-51/dataref-v1-window15@60c2e288e.

Issue 34afa7a. Same grid, two candidates, raw eligible cat6/7 counts, stock wins ties. The v1 control→selector diff applies directly to v2 train.py. Other code and 900s/no-adaptation budget unchanged. Member-wise verified against the v2 control: only train.py differs. Candidate archive SHA-256 38f549d6132a6f7895f011fe9d5bfca342a491ee89448ccfcb9c5eb738f3ca80, 112806 bytes, 14 files. Staged only; v2 control goes first.

Validation plan: rerun 72 synthetic v2 packer pairs against v2 dense targets; then four fresh D64/V512 six-layer CPU fits at T256/B2, 128 optimizer updates (65536 tokens), seeds 8/9. Same original 96 TRAIN sessions and 48 disjoint held TRAIN repositories, no extra stream in CPU diagnostic. Check within-pair tokenizer parity and UTF-8 roundtrip, sample up to 16 argument targets per repo, report pooled BPB differences and conditional paired-repo interval. Require both negative for transfer. Not an independent sample relative to v1 and not a dev/H100 measurement. Do not load v1 weights.
