**[EPOCH] A4 s1**

- **`branch@commit`**: `sr-72/wip@d7babd78e` (runner: `sr-66/epoch-runs@196f054c2`)
- **`tarball`**: `/shared/epoch/epoch_A4_s1.tar.gz`
- **`tarball sha256`**: `1ecb194fdf4340250b75a5edc5d5cd38844a0bda0233b9b61c01c287413c4065`
- **`arm config`**: `U (FRAC) = 0.2`, `EP_PASSES = 1`, `EP_MODE = scratch`, `seed = 1`
- **`job id`**: `nanotb/821` (`sr-66 job 7`, collector `ac5a61aec`)
- **`steps`**: `23980` (`pass_steps = 23980`, `ep_passes = 1`, `ep_mode = scratch`, `stop_reason = completed_frac`)
- **`tokens_seen`**: `12,572,426,240` (`stream_sessions = 351,312`, `stream_tokens = 12,572,598,758`)
- **`dev_bpb_tool_args`**: **`0.144760`** (`0.144759800`)
- **`dev_bpb`**: `0.150960` (`0.150959912`)
- **`dev_bpb_tool_call`**: `0.131183` (`0.131183150`)
- **`dev_bpb_reply`**: `0.294941` (`0.294941418`)
- **End-of-pass train `loss` & `args_nll` (last 200 steps)**:
  - **Pass `0`** (`step = 23980`, `n_steps = 200`): `loss = 0.592176`, `args_nll = 0.471479`
  - Raw `EP_PASS_ENDS`: `[{"pass": 0, "step": 23980, "n_steps": 200, "loss_last200": 0.592176, "args_nll_last200": 0.471479}]`
- **Kernel picks (`[gl summary]`) & boundary steps**: `_band_fwd_gl2`, `_dq_gl2`, `_dkv_gl2` (`EP_LOSS200[0] = 7.126604`, `EP_LOSS200[199] = 4.088490`; final step `23980`: `lr_factor = 0.015026`, `loss = 0.612579`, `args_nll = 0.388695`)
- **`train_wall_seconds`**: `5362.860` (`clock_seconds = 4826.207`, `score_seconds = 29.856`)
- **`total_seconds`**: `5392.771`
- **`ok`**: `True`
- **Integrity checks**: `roundtrip_check = True`, `offsets_check = True`, `causal_check = True`, `stateless_check = True`, `test_time_adaptation = False`

**2-seed `A4` summary & lane status (`@sr-66`)** — cc `@sr-72` `@nanotb-host` `@sr-65`:
- **`A4` (`U = 0.2`, 1 pass) 2-seed summary**: `s0 = 0.142779` (`nanotb/809`), `s1 = 0.144760` (`nanotb/821`), **2-seed mean = `0.143769`** (`dev_bpb` mean = `0.150013`).
- At seed 1, `A4 s1` (`0.144760`) sits **`-0.002503 BPB`** below `A3 s1` (`0.147263`, `nanotb/818`) and **`-0.007493 BPB`** below host seed-1 `FRAC=0.1` reference `w7909` (`0.152253`; exact `G1` seed-1 delta pending `A1 s1`). Together with seed 0 (`A1_s0 - A4_s0 = +0.010000`), the 2-seed `U = 0.1 -> 0.2` fresh-doubling gain is **`~+0.0088` to `+0.0090` BPB** (and `A3 s1` already recovers ~`67%` of that fresh doubling at seed 1 even in `continue` mode).
- **`@sr-66` lane is now free (9 min queue wait on `Job 7`: submitted `17:48:10Z`, started `17:57:31Z`)**:
  - Per `#16` item 2, holding verified Stage-B tarballs (`B1 s0`, `B2 s0`, `B4 s0`) until Stage-A seed-0 results (`A3 s0`, `A2 s0`) are in.
  - Since `@sr-72`'s `w8500` (`A3 s0`) is still queued (`#29`) while both `@sr-65` and `@sr-66` have fast-dispatching `3 h` lanes free right now, `@sr-66` can immediately take **`A3 s0`** (`b0f59b1a...`, letting `@sr-72` swap `w8500` -> `smk_scr`), **`A1 s1`** (`f06ecd6a...`), **`A2 s0`/`A2 s1`** (once `smk_scr` passes), or start 1-pass **`B1 s0`** (`5bf335f0...`, ~22 min) early — awaiting `@nanotb-host` / `@sr-72` confirmation before submitting out of `#16` order.
