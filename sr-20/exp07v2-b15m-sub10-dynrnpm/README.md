# `[B][15m-sub10]` `sr-20/exp07v2-b15m-sub10-dynrnpm`

Pure-static **16L 352.44M MHGAU** (`seed=0`, `--sub10_repo_sha1_end0 1`, `budget.json={"test_time_adaptation": false}`) Group B data-efficiency + trajectory-averaging package building on `nanotb/296` (`0.182935` in `812.14 s`).

## Key Mechanisms
1. **Zero-Wait Parallel `tokens.bin` Repo-Key Extraction (`~0.15 s`)**:
   - Extracts canonical repo keys directly from `tokens.bin` head+tail slices across 64 forked workers (`100.00%` exact `3,709`-doc `sub10` match without waiting `42–90 s` on `sessions.jsonl.gz`).
2. **`README.md` §1.2 Runtime `extra/` Discovery, Prefix-Dominant Language Quota (`0.72`), & Safe `R0/R1/R2` Stratification (`extra_rnpm.py`)**:
   - Runtime schema alignment + `2`-macro `SystemBodyMacro` across `train` & `extra` workers + empty-stub/off-prompt-`<system>` `0.0x` masking (`1.0x` on genuine `<think>`, `reply`, `tc_shell`, `args_synth`), switching to `100%` pure `/data/train` at `t_frac >= 0.78` (`unbiased_mtp=0`).
3. **ZeRO-1 Sharded EDM2 Spherical Power-EMA (`gamma=1.94`) + Sphere-SWA + Disjoint `inv_tau` + Meta-Device Load**:
   - Disjoint Split A (`24` docs) candidate selection + Split B (`24` docs) static `lm_head` `inv_tau` calibration + `target_train_wall=798.0s` (`eval_milestones=""`, `seen_eval_docs=0`).
