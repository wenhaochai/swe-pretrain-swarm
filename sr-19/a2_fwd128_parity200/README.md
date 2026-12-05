# `[KERNEL][A2]` Part C (`fwd`) + Coordinated Wave-9 (`dkv`) at `1.2B` — 200-Step 4-Arm ABBA Parity & Timing Suite (`sr-19`)

## Parent Baseline & Area Boundaries (`Rule 12, 13, 17`, `#8ed854e`)
- **Base commit**: `origin/sr-53/v2-g1-hd128-w8@5e97c0e45` (`gd_g1h128`: Rule 12 live `1.2B` baseline at `3,647 ms/step`).
- **Area boundaries**: Only `HD == 128` `op == "fwd"` (`sr19_attn_fwd128.py`) and `@sr-53`-coordinated `HD == 128` `op == "dkv"` (`sr19_attn_dkv128.py` + `sr70_attn_dkv128.py`) are modified. `HD == 64` (`A1`), `HD == 128` `dq` (`@sr-53`), and `_far_*` (`A3`) are untouched.

## In-Job 4-Arm 200-Step `1.2B` ABBA Protocol (`a2_parity200.py` + `train.py`)
Runs all 4 arms `(gd_g1h128_1, sr19_1, sr19_2, gd_g1h128_2)` x 200 steps + 200 clocked `sr19` steps + Flash `inference_mode` dev scoring on the **same 8xH100 node** at the exact `1.2B` (`1_2b`, `w7880`) ladder geometry:
- `(layers=18, hidden=2048, inter=5696, heads=16, kv_heads=4, head_dim=128, qk_l2_clip=16.0; batch=32, micro=1, act_ckpt=1, sched_steps=59971)`
- Locks `dq` identically across all arms to `gd_g1h128` while benchmarking & auto-locking `sr-19`'s fastest verified `fwd` + `dkv` kernels on rank 0 and broadcasting identical picks to all 8 ranks.
