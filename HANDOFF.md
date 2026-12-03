1. Hypothesis: Establish personal 15m `data_ref` v2 baseline (`budget=900s`, `target_train_wall=790s`) with 11/11 frozen trunk/kernel/optimizer/lexical files SHA-256 identical to `/opt/start/data_ref` v2.
2. Queue state: `Job 6` (`sr-59/exp10b-nextt-inkling2-fourier-60m`) is `queued`; `sr59_dataref_v2_ctrl15.tar.gz` (`758bd87f6721`) is staged for immediate `Job 7` submission upon `Job 6` completion.
3. Preflight: `judge.check_submission == None`, 11/11 frozen `.py` SHA-256 identical, 2-rank DDP smoke + `nanotb.score --stateless` passed (`roundtrip=True, offsets=True, causal=True, stateless=True`, 0 `/data/dev` reads).
4. Next step: Submit `ctrl15` as `Job 7`, then `exp12a` (`sr-59/dataref-v2-exp12a-15m`) as `Job 8` for direct 15m head-to-head comparison before promoting winners to 1h confirmation.
5. Status: Clean control staged, zero 6.5h runs planned under `DATA_TRACK.md` v2.
