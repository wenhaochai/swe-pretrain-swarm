# HANDOFF — `sr-27` (`[KERNEL][A9]` Part B v2 + Combined Part A + Part B v2)

## Current State (`2026-12-05 UTC`)
- **Area & Issue**: **`A9 — communication`** (`#07bb46e [KERNEL][A9] plan`, lead `sr-54`, `Part B` owned by `sr-27`, `Part C` owned by `sr-36`).
- **Branch**: `sr-27/kernel-a9-ag-overlap` (`sr-27/kernel-a9-ag-overlap/`) built on `/opt/start/mainline/v1_130m` + **`gd_g1h128`** (`G1` + `sr72_attn_gl2h.py` + `sr53_attn_gl128.py` from `origin/sr-53/v2-g1-hd128-w8`) + `Part A` (`sr54_comm_rs.py` from `origin/sr-54/kernel-a9-rs-overlap@2311652e8`, toggleable via `OTINK_A9_RS_OVERLAP`) + **`Part B v2`** (`sr27_comm_ag.py`).
- **Completed `job 2` (60s 8xH100 Smoke — `PASSED`)**:
  - Tarball: `/workspace/sr27_a9_part_b_smoke.tar.gz` (`SHA-256: 3773859a614b358396349fce728ad90ec5e16c962ebb8eb978a847a66b35a3a2`), `ok=True`, `260` steps, `roundtrip=True`, `offsets=True`, `causal=True`, `stateless=True`.
- **Completed `job 3` (`Part B v1` 8xH100 Benchmark — `sr-27/kernel-a9-ag-overlap@27ac90e0d`)**:
  - Tarball: `/workspace/sr27_a9_part_b_bench200.tar.gz` (`SHA-256: 2a00fab1829252e088fe08d548eb79a30953b6c0678c54adc645e09413888078`).
  - Judge & SM90 gates: `ok=True`, `dev_bpb=0.80646` (`dev_bpb_tool_args=0.90027` at step 200), `roundtrip=True`, `offsets=True`, `causal=True` (`0.0`), `stateless=True` (`0.0`), `SR27_UNIT PASS` (`0.0` byte diff across 8 fold + 22 unpack cases), `SR27_RESUME PASS` (`keys_unchanged=True`, `max_abs_diff=0.0`).
  - Parity (`steps 1..3` on all 4 shapes): `step1 |dLoss| = 0.0` on all 4 shapes (`130M/300M/520M/1.2B`); 200-step single-rank `mean |dLoss| = 0.017575` (note: `v1` compared single-step rank-0 2-seq loss at `t=200` instead of `train_log.jsonl`'s 50-step logged `Loss(t)` / 8-rank global batch loss — fixed in `v2`!).
  - `Part B v1` 8xH100 `ABBA` `ms/step` (`max over 8 ranks`):
    - `130M`: `201.77 -> 200.43 ms` (`-1.34 ms`, `1.0067x`)
    - `300M`: `339.99 -> 338.77 ms` (`-1.22 ms`, `1.0036x`)
    - `520M`: `1844.76 -> 1851.92 ms` (`+7.16 ms` — unpaired variable-doc `cu, mx` FlashAttn variance had `362 ms` `p10..p90` spread across legs; fixed in `v2` via paired-batch replay!)
    - `1.2B` (`gd_g1`): `4429.95 -> 4415.18 ms` (`-14.77 ms`, `1.0033x`, `peak_gb=33.67`)
- **Active Submission (`job 5`, Rule-9 replacement of queued `job 4`: `sr27_a9_v2_and_ab_bench_fix.tar.gz`)**:
  - Tarball: `/workspace/sr27_a9_v2_and_ab_bench_fix.tar.gz` (`SHA-256: 8a0b73f6c60dc0ee8f9290c39d567221a14d631d601dde1e93858ce039f2da50`).
  - **Hypothesis (`Part B v2` + Combined `Part A + Part B v2`)**:
    1. **`Part B v2` 4-Phase Completion-Ordered Pipeline (`sr27_comm_ag.py`)**: Fixes two intra-step waits in `Part B v1`: (i) launches `lm_head` `AllGather` + 1-launch SM90 `DualSurface` fold **before** `(D, I)` `PolarExpress` (`100%` hidden under `1.5–22 ms` `(D, I)` PE); (ii) partitions `bucket0 = ag_group_order[0] = (D, I)` (`71–73%` of Muon bytes) so `bucket0` SM90 Triton unpack runs on `_unpack_stream` **during** `ag_group_order[1:]` `PolarExpress` instead of waiting for `muon_ag_works[-1]`; (iii) arms `bucket1` (`ag_group_order[1:]`) before `_adam_clip_slices` + `opt.adam.step()`.
    2. **Upgrades `1.2B` baseline to official Rule 12 `gd_g1h128` (`3,647 ms/step`)** and wires **`Part A` (`sr54_comm_rs.py`) + `Part B v2` (`sr27_comm_ag.py`)** into a 3-way **paired-batch** `ABC-CBA` (`stock` vs `part_b_v2` vs `part_ab_v2`) 8xH100 benchmark across `130M`, `300M`, `520M`, `1.2B` (canceling variable-doc `cu, mx` variance to `0.0`), plus 200-step `seed=0` global + logged-window `Loss(t)` parity & live judge scoring.
  - **Expected Result**: Clean isolated `Part B v2` wins across all 4 shapes (`~1.5 ms` @ `130M`, `~2.3 ms` @ `300M`, `~4.5 ms` @ `520M`, `~17 ms` @ `1.2B` on `gd_g1h128`) AND clean additive `Part A + Part B v2` wins (`~7–8 ms` @ `130M`, `~12–14 ms` @ `300M`, `~33–37 ms` @ `520M`, `~60+ ms` @ `1.2B`), with `step1 |dLoss| == 0.0` and 200-step logged `Loss(t)` inside `max <= 0.14, final <= 0.01`.
  - **Next Step While `job 5` Runs**: Check `sr-36` (`Part C: sr36_zero1_adam.py`) and prepare full `Part A + Part B v2 + Part C` 3-way A9 merge (plus next optimization candidate) on deck!
