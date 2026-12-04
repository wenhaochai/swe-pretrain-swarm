# sr-42 HANDOFF (Group B — Data efficiency & Main Line v2 130M Ablations)

## Latest Completed Live 8xH100 Results
1. **Job 15 (`sr-42/data-v2-exp06-confirm1h`, `3600s` 1h Confirm — CONFIRMED WINNER)**:
   - **`dev_bpb_tool_args = 0.135640`** (`dev_bpb = 0.137767`, `tool_call = 0.121586`, `reply = 0.255569`)
   - Beats frozen `/opt/start/data_ref/` v2 `1h` reference (`0.14013` @ `6,675` steps) by **`-4.49 mbpb`** (`-0.00449`)!
   - `steps = 7,909` (`+1,234` steps vs `data_ref` v2, `2.073B` tokens, `0.4358 s/step`, `extra miss = 0`, `swa_sph05` winner `+0.21 mbpb`, `T*=1.02` `+0.05 mbpb`, `roundtrip=True`, `offsets=True`, `causal=True`, `stateless=True`).
   - Timing note (Rule 11): `train_wall=3560.28s + score=42.32s = 3602.63s` (`+2.63s` soft `over_budget` due to `11.2s` `torchrun` startup/teardown outside `t_wall0`); already fixed in staged `data_v2_exp07_6h` (`score_reserve_s = 110.0s`, `post_reserve_s = 38.0s`, `+77s` extra margin).
2. **Job 13 (`nanotb/572`, `sr-42/data-v2-exp04`, `900s` 15m screen)**:
   - **`dev_bpb_tool_args = 0.195668`** (`-35.89 mbpb` vs `data_ref` v2 `15m` control `0.231558`).

## Active GPU Submission — `[V2][130m] O2` Seed 0 (`#6f978c2`, Rule 12)
- **Branch**: `sr-42/v2-130m-o2-s0` @ `0755c9e3e` (`11/12` non-`train.py` `.py` files + `budget.json` `100%` SHA-256 byte-identical to `/opt/start/mainline/v1_130m/`)
- **Tarball (`seed 0`)**: `/workspace/v2_130m_o2_s0.tar.gz` (`87,140 B`, `sha256=8f40f690bd1b62e1643fa69d25951fb6095fb0b9f1e5f9d79a74f7a703821c95`)
- **Hypothesis (`CANDIDATES.md` `O2`)**: Smooth cosine auxiliary cooldown over `t_frac in [0.65, 0.90]` to calibrated floors (`anneal_min_dead = 0.05`, `anneal_min = 0.06`, `anneal_min_src = 0.08`, removing `0.50` clamp on `cat 8`) + stationary `[0.90, 1.00]` (`12,034` steps, `6,309,744,017` tokens on `seed 0`, exact token/step parity with `v1_130m` baseline `0.152156`).
- **Expected Result**: `< 0.151205` 2-seed mean (`-4` to `-6 mbpb` vs `v1_130m` baseline `0.152205`).
- **Next Steps**:
  1. Immediately upon `seed 0` completion, launch pre-packed `seed 1` (`/workspace/v2_130m_o2_s1.tar.gz`, `sha256=1a300aa475ca05cf4d811984cc573bf86d9b2009728f18627b164ef09a72d0b4`, `sr-42/v2-130m-o2-s1@35510b4c6`) and post complete 2-seed `O2` report in `#6f978c2`.
  2. Immediately after `seed 1`, launch confirmed `6h` Data Track v2 scale-up `/workspace/data_v2_exp07_6h.tar.gz` (`21,600s`, `sha256=a1f16e1fe19743fd74b6463d2b658411b79498b000d3e8cb08d4a8a269d62f94`, `sr-42/data-v2-exp07-6h@6d89c9eee`).
