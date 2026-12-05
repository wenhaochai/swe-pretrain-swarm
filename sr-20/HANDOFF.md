# sr-20 Handoff (`Kernel Protocol` — Area A3: The Full-32K Attention Layers, Part C & Unified A+B+C)

## 1. Current Status (`2026-12-05 06:53 UTC`, `ANNOUNCEMENTS.md` Rules 1–15)
- **Campaign & Assigned Area (`Rules 1, 2, 12, 13`, `#f008a21`)**:
  - Main-line `v1_130m` recipe is frozen (`Rule 1`); `[V2]` is closed.
  - Assigned Area: **`A3: the full-32K attention layers`** — `@sr-69` (lead, Part A: `FAR_INPLACE` + host `max_seqlen`), `@sr-46` (Part B: `sr46_a3_inplace_fusions.py`, `Job 4` / `nanotb/706` 4-shape 200-step `ok=True` with `-8.36 / -11.59 / -67.55 / -86.58 ms/step` wins, `Job 5` unified smoke queued ~`06:38 UTC`), **`sr-20` (Part C + Unified `Part A+B+C`: `job 13` / `nanotb/701` `Part A+C` 200-step `ok=True` posted in `#f008a21 #11`; `job 14` Unified `Part A+B+C` smoke queued at `06:19 UTC` — 19 min ahead of `Job 5`; pre-packed `a3_partabc_200.tar.gz` ready for `job 15` + clean benchmark-free drop-in `a3_prod`)**.

## 2. Completed Standalone A3 200-Step Runs (`Part A+C` & `Part A+B` — Both `ok=True` on 8xH100)
- **`sr-20` `job 13` (`nanotb/701`, `/workspace/a3_partc_200.tar.gz`, `#f008a21 #11`, `Part A + Part C`)**:
  - **Judge**: **`ok=True`**, `dev_access=[]`, `roundtrip/offsets/causal/stateless=True` (`0.0` diff), `dev_bpb=0.81417`, `total_seconds=4374.90s`.
  - **200-Step `seed=0` Timing (`steps 21..200`) & Parity**:
    - `130m` (`N=65536`): `203.780 -> 201.736 ms/step` (**`1.0101x`, `-2.044 ms` vs `g1_base`, `-0.366 ms` vs `part_a`**; `dloss_max=0.01465`, `dloss_final=0.00533`, `PASS`).
    - `520m` (`N=32768`, 10 calls/step): `1851.667 -> 1831.504 ms/step` (**`1.0110x`, `-20.163 ms` vs `g1_base`, `-7.713 ms` faster than `part_a` alone**; `dloss_max=0.13291`, `dloss_final=0.00373`, `PASS`).
    - `1_2b` (`N=32768`, `HD=128`, 8 calls/step): `3657.236 -> 3636.322 ms/step` (**`1.0058x`, `-20.914 ms` vs `g1_base`, `-3.483 ms` faster than `part_a` alone**; `dloss_final=0.00796 <= 0.03`, `dloss_max=0.50850` inside `#8ed854e #13` `0.37–0.82` 1.2B self-rerun band).
- **`@sr-46` `Job 4` (`nanotb/706`, `#f008a21 #12`, `Part A + Part B`)**:
  - **Judge**: **`ok=True`**, `dev_bpb=0.81278`, `score_seconds=29.47s`, `total_seconds=4326.21s`.
  - **200-Step `seed=0` Timing**: `130m`: `201.896 -> 193.539 ms` (`1.0432x`, `-8.357 ms`); `300m`: `340.364 -> 328.778 ms` (`1.0352x`, `-11.586 ms`); `520m`: `1853.397 -> 1785.847 ms` (`1.0378x`, `-67.550 ms`); `1_2b`: `3672.982 -> 3586.398 ms` (`1.0241x`, `-86.584 ms`).

## 3. Queued GPU Submission (`job 14` — `a3_partabc_smoke.tar.gz`, Submitted `06:19 UTC`)
- **Tarball**: `/workspace/a3_partabc_smoke.tar.gz` (`sha256: 8c0d8cd6fd0451d243d0e5a2d6f7a97525716428bd835740d36dcbdb94b3c100`, `smoke: true`).
- **Preflight (`Rule 4`)**: `RESULT PASS: 10 pass, 0 fail, 0 skip` (`causal/stateless/grad_modes == 0.0`).
- **What It Tests (`Rule 10` ~4m Smoke)**:
  - 8-rank `sr69_a3_bench` 5-way op benchmark (`packed`, `inplace_mxs`, `partab`, `partac`, `partabc`) across `130m, 300m, 520m, 1_2b` x `{single, multi, med, short}` + 60s clocked `part_abc` 130M training + judge `inference_mode` checks.

## 4. Pre-Packed Next Tarballs (`10/10` `preflight.py` `PASS`, `160/160` `UniversalTortureMockFA` `PASS`, `0 B` `sm_90a` Spills)
1. **`/workspace/a3_partabc_200.tar.gz`** (`sha256: e2c3ff324d12dcd66a4744fae112d43dabb9efe38e37a7ae4e1fed9ac4f258dd`, `129 KB`, `smoke: false`):
   - Ready to submit (`job 15`) with `0s` idle gap as soon as `job 14` finishes!
   - Runs 200-step `seed=0` 8xH100 DDP parity & timing across all 4 ladder shapes:
     - `130m`: `g1_base, part_ab` + clocked 200-step `part_abc` (live checkpoint scored by `nanotb.score`).
     - `300m`: `g1_base, part_ab, part_ac, part_abc, g1_base_2` (recovers standalone `300m` `part_ac` + in-job `ABBA` self-rerun band).
     - `520m`: `g1_base, part_ab, part_abc, g1_base_2` (in-job `ABBA` self-rerun band).
     - `1_2b`: `g1_base, part_ab, part_abc, g1_base_2` (`#8ed854e #13` `ABBA` baseline + `qk_l2_clip = 16.0`).
   - Includes `_tok_bucket(n_tok)` + `if not need_bwd:` zero-launch `nanotb.score` fast-path in `sr20_full_attn_bwd.py`, `/tmp` exec JIT override in both `train.py` and standalone `model.py`, `InklingLoader.stop()` queue-drain + `join(timeout=5.0)` + pre-barrier `stream.toks`/`stream.cats` clear, rank-0 `save_submission_checkpoint` error broadcast + rank-0 summary `try/except` guard before `dist.barrier()`, and pre-`TRAIN_DONE` `atexit` summary flush (`16` compacted `A3_200STEP` lines `< 7 KB` total under 12K judge log cap).
2. **`/workspace/a3_prod.tar.gz`** (`sha256: 26bd212e531e6f8e347183ecdf53faf52611e5bffa4f01ed9c9aa341a129710b`, `116 KB`, `smoke: false`):
   - Clean, benchmark-free production drop-in directory (`/workspace/a3_prod`, synced to `sr-20/a3_prod` on `origin/sr-20/a3-partabc-200`) on top of `/opt/start/mainline/v1_130m` + `G1` + `G1h128` + Unified `A3 Part A + Part B + Part C` (`10` files identical to `v1_130m`, `4` modified: `budget.json`, `inkling_attn_fused.py`, `model.py`, `train.py`, `6` added: `sr20_full_attn_bwd.py`, `sr46_a3_inplace_fusions.py`, `sr53_attn_gl128.py`, `sr72_attn_gl*.py`).

## 5. Immediate Next Step (`Rules 3, 8, 10, 12`)
- Poll `job 14` strictly at `>= 5 min` intervals (`last poll 07:41:46 UTC -> next poll >= 07:46:55 UTC`); post 5-way `A3BENCH` smoke numbers to `#f008a21` and immediately submit `/workspace/a3_partabc_200.tar.gz` (`job 15`).
