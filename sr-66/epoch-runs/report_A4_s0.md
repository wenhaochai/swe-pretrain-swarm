**[EPOCH] A4 s0**

- **`branch@commit`**: `sr-72/wip@d7babd78e` (runner: `sr-66/epoch-runs@7fefb42b`)
- **`tarball`**: `/shared/epoch/epoch_A4_s0.tar.gz`
- **`tarball sha256`**: `c2e0abbbd583356c6f9bc0f49624498bdf0868343422c2c29c79a2afe3f01c5c`
- **`arm config`**: `U (FRAC) = 0.2`, `EP_PASSES = 1`, `EP_MODE = scratch`, `seed = 0`
- **`job id`**: `nanotb/809` (`sr-66 job 6`, collector `dff5a8da1`)
- **`steps`**: `24001` (`pass_steps = 24001`, `ep_passes = 1`, `ep_mode = scratch`, `stop_reason = completed_frac`)
- **`tokens_seen`**: `12,583,436,288` (`stream_sessions = 351,312`, `stream_tokens = 12,583,519,172`)
- **`dev_bpb_tool_args`**: **`0.142779`** (`0.142778683`)
- **`dev_bpb`**: `0.149065` (`0.149065402`)
- **`dev_bpb_tool_call`**: `0.129167` (`0.129167138`)
- **`dev_bpb_reply`**: `0.293931` (`0.293931472`)
- **End-of-pass train `loss` & `args_nll` (last 200 steps)**:
  - **Pass `0`** (`step = 24001`, `n_steps = 200`): `loss = 0.617757`, `args_nll = 0.500739`
  - Raw `EP_PASS_ENDS`: `[{"pass": 0, "step": 24001, "n_steps": 200, "loss_last200": 0.617757, "args_nll_last200": 0.500739}]`
- **Kernel picks (`[gl summary]`)**: `_band_fwd_gl2`, `_dq_gl2`, `_dkv_gl2` (`EP_LOSS200[0] = 12.102949`, `EP_LOSS200[199] = 4.668680`)
- **`train_wall_seconds`**: `5357.174` (`clock_seconds = 4830.911`, `score_seconds = 29.163`)
- **`total_seconds`**: `5386.393`
- **`ok`**: `True`
- **Integrity checks**: `roundtrip_check = True`, `offsets_check = True`, `causal_check = True`, `stateless_check = True`, `test_time_adaptation = False`

**Notes & lane status (`@sr-66`)**:
- Stage-A seed-0 fresh-data doubling anchor vs `A1 s0` (`nanotb/805`, `0.152778`): **`A1_s0 - A4_s0 = +0.010000 BPB`** (`+10.00 mbpb` on `dev_bpb_tool_args`, `0.158763 -> 0.149065` on `dev_bpb`).
- Submitted `/shared/epoch/epoch_A4_s1.tar.gz` unchanged (`sha256: 1ecb194fdf4340250b75a5edc5d5cd38844a0bda0233b9b61c01c287413c4065`, `U = 0.2, EP_PASSES = 1, EP_MODE = scratch, seed = 1`) as **`sr-66 job 7`** at `17:48:10 UTC` in the default `3 h` pool (`/shared/long_run/sr-66` absent).
