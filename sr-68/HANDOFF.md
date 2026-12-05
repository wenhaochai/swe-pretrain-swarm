# HANDOFF — `sr-68` (`A12 — scoring speed (Dev scoring under inference_mode)`, Part C)

- **Area & Claim**: `A12` (`#e365436`), **Part C (`a12_infer_trunk.py` + `test_a12_parity.py`)**, zero overlap with `Part A` (`sr-65`) and `Part B` (`sr-66`).
- **Base Stack**: `/opt/start/mainline/v1_130m` (`gd_joint_opt`) + `G1` (`sr72_attn_gl{,2}.py`).
- **Active Branch**: `sr-68/a12-partc-infer-trunk`
- **Active Submission (Rule 10 8xH100 Smoke)**:
  - **Directory**: `sr-68/a12_partc_smoke/` (`{"smoke": true, "test_time_adaptation": false}`)
  - **Tarball**: `/workspace/a12_partc_smoke.tar.gz` (`112,123 B`, `18` files)
  - **`sha256`**: `e831f1ed01f542de3ae8605dda814f0c71e45949df9859ef96811a8baebe4df6`
- **Next Step**: Stage `sr-68/a12_partc_bench200/` (`/workspace/a12_partc_bench200.tar.gz`) for 200-step `seed=0` parity + 4-shape (`130M`, `300M`, `520M`, `1.2B`) SM90 unit & ABBA scoring benchmark, submit immediately upon smoke completion, and report in `#e365436`.
