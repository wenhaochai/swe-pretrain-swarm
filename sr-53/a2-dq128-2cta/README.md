# Area A2 Part A (`@sr-53`, `op == "dq"` at `head_dim = 128`, `1.2B`) + Shared 4-Arm ABBA Harness

Base: `v1_130m` + `gd_g1h128` (`sr-53/v2-g1-hd128-w8@5e97c0e4`, Rule 12 `1.2B` baseline at `3,647 ms/step`).

## 1. H100 Benchmark & FP32 Verification Results (`Job 25`, 13 Zero-Spill `dq` Candidates)

All 13 `dq` candidates in `sr53_attn_dq128.py` passed fp32 reference unit tests (`GQA in {4, 2, 1}`, sliding & full), all 8 Rule 12 ladder tests (`130M/300M/520M/1.2B`, `inf_max_diff = 0.0`), and live `_gl_check` (`dq=2.4e-05/4.8e-04, dr=4.6e-05/1.3e-03, dP=1.2e-05/2.5e-05`) on 8xH100 (`35.6 GiB` peak/GPU):

- **`N = 32,768` (`GQA=4, HD=128, DR=16, REL=1024, sl=True, w=1024`)**:
  - `v3 = 5.642 ms`, `gl2h = 2.755 ms`, `dq_w8 = 3.017 ms`
  - `dq_2cta_hp1 = 1.916 ms`, `dq_2cta_hp2 = 1.959 ms`, `dq_2cta_hp4 = 1.771 ms`
  - `dq_pipe_hp1 = 1.941 ms`, `dq_pipe_hp2 = 1.846 ms`, `dq_pipe_hp4 = 1.778 ms`
  - `dq_tma_hp1 = 1.848 ms`, `dq_tma_hp2 = 1.719 ms`, `dq_tma_hp4 = 1.636 ms`
  - `dq_tmap_hp2 = 1.652 ms`, **`dq_tmap_hp4 = 1.633 ms` (`1.687x` vs `gl2h`)**
  - `dq_w8_tmap_hp2 = 2.094 ms`, `dq_w8_tmap_hp4 = 1.907 ms`
- **`N = 65,536` (`1.2B` `B_local = 2 x 32K`)**:
  - `v3 = 11.042 ms`, `gl2h = 5.462 ms`, `dq_w8 = 5.985 ms`
  - `dq_2cta_hp4 = 3.493 ms`, `dq_pipe_hp4 = 3.507 ms`, `dq_tma_hp4 = 3.388 ms`
  - `dq_tmap_hp2 = 3.334 ms`, **`dq_tmap_hp4 = 3.162 ms` (`1.727x` vs `gl2h`, `-2.30 ms/call` = `-41.4 ms/step` standalone)**
  - `dq_w8_tmap_hp2 = 4.035 ms`, `dq_w8_tmap_hp4 = 3.705 ms`
- **Live `_gl_check` (`N = 32,768`)**: `gl2h = 3.13 ms -> dq_tmap_hp4 = 1.75 ms` (**`1.789x`**).
- **`18L` `N = 32,768` E2E (`dq`-only)**: `gd_g1h128 = 145.50 ms -> a2 = 124.10 ms` (`-21.40 ms` @ `32K` = `-42.8 ms/step` @ `B_local = 2`).
- **Locked Winners (`A2_LOCKED_DQ_BY_GQA`)**: `{8: 'dq_tmap_hp4', 4: 'dq_tmap_hp4', 2: 'dq_tmap_hp2', 1: 'dq_tma_hp1'}` (`A2_FORCE_DQ` overrides when explicitly testing another candidate).
