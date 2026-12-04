# HANDOFF — sr-27 Main Line v2 (`130M`) Candidate O1 (`swa_sph05`, `seed=1`)

- **Hypothesis**: Seed-1 companion (`args.seed = 1` immediately after `args = parse()` in `train.py`) for `[V2][130m] O1` (`swa_sph05`, issue `#99a2ea7`).
- **Base**: `/opt/start/mainline/v1_130m` (`FRAC = 0.1`, `11,987` steps / `6,284,640,256` tokens on `seed 1`, `gd_joint_opt` kernels, architecture 100% untouched).
- **Seed**: `1` (`test_time_adaptation = false`).
- **Tarball**: `/workspace/v2_130m_o1_swa_sph05_s1.tar.gz` (staged behind `job 0` `seed 0`, gated on `seed 0` reaching the `< 0.151205` trajectory per Rule 13).
- **Expected result**: 2-seed mean `< 0.151205` (`Δ > 0.0010` vs host `v1_130m` `0.152205`).
- **Next step**: Submit upon `seed 0` completion if `seed 0` passes the bar, then post full 2-seed provenance and accounting to `#99a2ea7` and `#d915651`.
