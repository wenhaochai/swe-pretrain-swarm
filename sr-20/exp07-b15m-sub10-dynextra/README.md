# sr-20/exp07-b15m-sub10-dynextra

Pure-static Group `[B][15m-sub10]` (`<= 900s`, `seed=0`) 1-axis causal ablation of runtime-discovered `/data/train/extra/` streaming (`dyn_extra.py`) + 20-category `ExtraRoleGate` + Pass-Adaptive Pure-Target WSD Cooldown on top of `sr-26/exp06-affine-dualsurf-sub10@a00fd465` (`nanotb/253`: `0.32385` in `832.6s`).

## Changes vs `sr-26/exp06-affine-dualsurf-sub10@a00fd465`
1. **100% `README.md` §1.2 Runtime-Discovered `/data/train/extra/` Streamer (`dyn_extra.py`)**: Probes `<data>/train/extra/*/sessions.jsonl.gz` in `~2.6s` with zero hardcoded subset or tool names, requiring empirical `<think>` presence and `>= 0.75` invocation-weighted `<tool_call>` overlap (`resolved == 1`), canonicalized `holdout_repos` exclusion, per-repo anti-clumping caps, and 8-rank `3.0M tok/s` zero-PyTorch background streaming.
2. **20-Category `ExtraRoleGate` (`cats 10..19`) + Non-Skipping `StageLoader` Cursors**: Zeroes off-distribution extra system prompts (`0.0x`), downweights off-policy `think/reply/tc_shell` (`0.16x`) and `tool_dead/user` (`0.25x`), preserves `1.0x` on repo-grounded `<tool_args>` & `copy_src`, and cools `p_extra` `0.72 -> 0.00` over `t_frac in [0.72, 0.88]` so the final `12%` + `Sphere-SWA` train on `100%` target `/data/train`.
3. **Harness & Collective Hardening**: Multi-byte UTF-8 tiling `CopyTikTok.token_offsets` fix (`bc3afa32`) and Rank-0 `try/except` fallback guards across all 4 `dist.broadcast_object_list` sites.
