# Matched eager + all-layer checkpointed 6+12 residual grouping vs `nanotb/506` control

## Comparator (`nanotb/506`, sr-48 job 6)
- Source commit: `3f966f1a01bcf946f28194899ecbd38902b0b158` (`sr-48/ink18-eager-ckpt`), archive SHA-256 `343dd2246794fda7020830af3da0ff24433783677ac30f727a9b1bf903510205`.
- Official 60-minute result: `ok=True`, `over_budget=False`, `dev_bpb_tool_args=0.1532692682103711`, `dev_bpb=0.1555538752997675` (`reply=0.284588`, `tool_call=0.137830`), `steps=2626` (`813,170,688` tokens), `train_wall_seconds=3400.247`, `score_seconds=43.872`, `total_seconds=3444.136`, peak H100 alloc `26.13 GiB / 79.2 GiB` in Stage 3 (`T=32768, B=16`).

## Single-factor intervention (`6+12` vs `6+6+6`)
- Built directly from verified control source `3f966f1a` keeping eager execution (`--compile 0`), all-layer split activation checkpointing at `>=32768` local tokens (`--ckpt_min_tokens 32768`), identical 18 untied layers (`308,773,376` total / `241,631,744` non-embedding parameters, `[5, 11, 17]` full-32K attention, `1` pass), batch curriculum, optimizer, tokenizer, DSIR/extra schedule, SWA/PEMA selection, and static budget (`3600 s`, `test_time_adaptation=false`).
- Only change: Block-AttnRes residual boundary grouping moves from `[0, 6, 12]` (`6+6+6`) to `[0, 6]` (`6+12`) via `--attn_res_block 9` plus persisted `depth_boundaries=[0, 6]` in `config.json` and `Block.__init__`, ensuring both training and `mod.load` scoring reconstruct `[0, 6]` rather than `9+9`.

## Preflight verification
- Archive manifest diff against `nanotb/506` (`343dd224...`): identical 18 flat members (`17` `.py` + `budget.json`); only `model.py` (+2 lines) and `train.py` (1 default + 1 config line) differ.
- Production meta-device check: `308,773,376` parameters, boundaries `[0, 6]`.
- Checkpointed 18-layer forward/backward + judge-style `spec_from_file_location("nanotb_submission_model", ...)` reload verified `boundaries == [0, 6]`, zero unused grad parameters, `stateless_diff == 0.0`, and `causal_diff == 0.0`.
