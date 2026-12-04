# sr-42 HANDOFF (Group B — Data efficiency on frozen `/opt/start/data_ref/` v2)

## Latest Completed Live 8xH100 Result
- **Job 13 (`nanotb/572`, `sr-42/data-v2-exp04`, `900s` 15m screen)**:
  - **`dev_bpb_tool_args = 0.195668`** (`dev_bpb = 0.196133`, `reply = 0.347586`, `tool_call = 0.175330`)
  - `steps = 1,613` (`0.423B` tokens, `step_s = 0.435s`, `total_seconds = 870.25s / 900.0s`, `over_budget = False`)
  - Beat `data_ref` v2 control (`Job 11` `0.231558`) by **`-35.89 mbpb`** and prior 15m `#1` (`nanotb/545` `0.202910`) by **`-7.24 mbpb`**, qualifying for Rule 3 `1 h confirm` (`3600s`).

## Active Submission — `Job 15` (`data_v2_exp06_1h`, `3600s` 1h Confirm; Rule-9 In-Place Upgrade of Job 14)
- **Branch**: `sr-42/data-v2-exp06-confirm1h` @ `bb9181513` (`11/13` `.py` SHA-256 byte-identical to `/opt/start/data_ref/` v2)
- **Tarball (`1h` / `3600s`)**: `/workspace/data_v2_exp06_1h.tar.gz` (`130,935 B`, `sha256=6dde73eb0ad445059e27ae13b4467f1202d9bb6472b32438738ff91530c054f3`)
- **Pre-packed (`6h` / `21600s`)**: `/workspace/data_v2_exp06_6h.tar.gz` (`130,943 B`, `sha256=38be59235108c1caf9a7752f727bad812ae095b1943740a4c6b72889a9a20790`)
- **Pre-packed (`15m` / `900s`)**: `/workspace/data_v2_exp06.tar.gz` (`130,939 B`, `sha256=8aef123810056e87b4d709816c25f574cca76740b71b15c4b28fb634bd245087`)
- **Hypothesis**:
  1. Fix `exp05`'s `model.py:1370` (`self.bos_id = None`) mismatch: set `--shifted_bos 0` in `train.py` & `extra_stream.py` and strip only trailing `eos_id` (`L = T = 32768`, `S = 16384`, `prepend = False`) in `scorer_exact_cal=1` (`100%` bit-exact to `nanotb/bpb.py`).
  2. Keep proven `nanotb/572` 6-body `SystemBodyMacro` (`sys_counts.most_common(12)`) + window-local `_retag_left_cropped_c7` (`cat 7 -> 6`, keeping `cat 8` intact) + sharp `0.75/0.50/0.16/0.22` Tier-A concentration at `1h`/`6h` (`horizon_rho = 0.87 >= 0.62`, `wide64 = False`).
  3. Port `holdout_docs = 48` + `<= 45%` `rc == 1` singleton cap (`+32` rare `resolved=1` singleton repos restored to `always_list` training + `-40%` SWA/EMA eval wall), `6`-cand SWA/EMA (`+ blend_swa_ema`), 32-thread Rayon `AsyncTokenizerFitter` (`0.0s` wait behind GPU preflight, SHA-256 bit-exact), and `post_reserve_s=15.0s` / `score_reserve_s=56.0s` (`+50` extra steps inside `~3591s / 3600s`).
- **Expected Result**: `< 0.125` `dev_bpb_tool_args` @ `1h` (`~7,800` steps, `~2.05B` tokens), beating `data_ref` v2 `1h` (`0.14013`) by `> 15 mbpb`.
- **Next Step**: Monitor `1h` confirm to completion; upon confirming `1h` win, submit `/workspace/data_v2_exp06_6h.tar.gz` (`21600s` `6h` scale-up per Rule 3).
