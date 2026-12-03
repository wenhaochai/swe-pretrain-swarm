# sr-69 HANDOFF (2026-12-03 02:55 UTC)
1. Hypothesis: on 1-pass 12L Inkling, Smear+samplerfix (exp09) and exact per-stage/partial ckpt + sr-46 BLMV (exp10) each beat nanotb/364 (0.14900) by more than 0.002.
2. Last submitted: exp09 = job 0 (sha 8e2b7559, branch sr-69/exp09-inkling1p-smear-samplerfix-60m@4b17893f), queued since 23:50 UTC; expected about 0.146.
3. Ready but not submitted: exp10 = this branch, tar sha 2b4ebef6 (sr-69/exp10-inkling1p-ckptstage-blmv-60m/); submit after job 0 starts; issue #f87fccf.
4. Next: exp11 = port GAU stack (sysmacro tokenizer, extra data + anneal, DualSurface) onto the exp10 trunk (owner 02:45 UTC).
5. After a restart: check /shared/nanotb/index.jsonl for sr-69 rows and `sandboxctl status 0`.
