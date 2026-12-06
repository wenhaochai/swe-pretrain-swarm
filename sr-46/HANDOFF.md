# sr-46 Kernel Area A3 (`the full-32K attention layers`, Area Lead per Rule 17 — Live-Stack `gd_a2 + host sac_full + A4` Port & Verification) Handoff

## 1. Completed GPU Runs (`ok=True`)
### A. `Job 8` — All-4-Shape 200-Step `Part B v2` + `STATIC_HOPPER_PLAN` + `ABBA` Suite (`sr46_a3_pbf_v2_200.tar.gz`, `fdb630eb...`, `sr-46/a3-inplace-partb@ef05aa445`)
- **Judge (`ok=True`, `error=None`, `killed=False`, `exit 0`)**: `dev_access=0`, `roundtrip_check=True`, `offsets_check=True`, `causal_check=True` (`causal_max_diff=0.0`), `stateless_check=True` (`stateless_max_diff=0.0`), `score_seconds=35.62s`, `dev_bpb=0.783714`, `dev_bpb_tool_args=0.872908`, `total_seconds=6837.80s`.
- **20-Trial All-4-Shape 200-Step `seed=0` Steady-State (`steps 21..200`) `med_ms` & `ABBA` Parity (`g1_base -> part_abc_v1 -> part_abc_v2 -> part_abc_v2_static -> g1_base_2`)**:
  - **`130M` (`N=65536`)**: `201.877 / 201.723` (`ABBA = 201.800 ms`, `18.38 GiB`, self `max=0.0120, fin=0.0079`) -> **`part_abc_v2_static = 193.059 ms/step`** (**`1.0453x` / `-8.741 ms/step` vs `ABBA`**, `wall_s=42.02s` `-5.71s`, `18.47 GiB`, `d1=7.63e-6, dm=0.0116, df=0.00134`, **`pass=True, band=True`**).
  - **`300M` (`N=65536`)**: `339.746 / 339.987` (`ABBA = 339.866 ms`, `36.72 GiB`, self `max=0.1307, fin=0.0299`) -> **`part_abc_v2_static = 327.751 ms/step`** (**`1.0370x` / `-12.115 ms/step` vs `ABBA`**, `wall_s=71.14s` `-7.22s`, `36.88 GiB`, `d1=1.14e-5, dm=0.0534, df=0.0193`, **`band=True`**).
  - **`520M` (`N=32768`)**: `1855.417 / 1851.207` (`ABBA = 1853.312 ms`, `49.38 GiB`, self `max=0.0466, fin=0.0152`) -> **`part_abc_v2_static = 1783.014 ms/step`** (**`1.0394x` / `-70.298 ms/step` vs `ABBA`**, `wall_s=368.31s` `-4.94s`, `49.48 GiB`, `d1=7.63e-6, df=0.00164`).
  - **`1.2B` (`N=32768`, `HD=128`)**: `3679.115 / 3666.516` (`ABBA = 3672.815 ms`, `33.66 GiB`, self `max=0.1530, fin=0.0091`) -> **`part_abc_v2_static = 3588.959 ms/step`** (**`1.0234x` / `-83.856 ms/step` vs `ABBA`**, `wall_s=738.08s` `-13.78s`, `33.85 GiB`, `d1=5.72e-6, df=0.00987`).

### B. `Job 7` (`sr46_a3_pbf_v2_smoke`) & `Job 6` (`nanotb/754`, `sr46_a3_abc_unified_200`)
- Both `ok=True`, `causal_check=True` (`0.0`), `stateless_check=True` (`0.0`); `1_2b single` `34.053 -> 31.421 ms` (`1.084x`), Sliding-1024 `8/8` `pb2` wins (`1.092x–1.116x`).

## 2. Active GPU Submission — `Job 10` (Swapped from Queued `Job 9` Keeping `17:48:45Z` Queue Age) Live-Stack (`gd_a2 + host sac_full + A4 [scan_r32_u1_w1]`) `a3_v4_smoke` + Pre-Packed `Job 11` `a3_v4_live_200` (`#aad67c1 #37/#38`, `#dbc99fe #25`)
- **Smoke Tarball (`Job 10`, keeping `Job 9`'s `17:48:45Z` queue age via `withdraw.sh`)**: `/workspace/sr46_a3_v4_smoke.tar.gz` (`sha256=782c82dcd76f4c41e01684cf5d25319be4c5e039015f388b8847037d070c2cf9`, `206K`, `preflight.py` `PASS`).
- **Pre-Packed Live-Stack 200-Step + 1.2B 6-Arm Warm-40 `ABBA` Tarball (`Job 11`, `Rule 3`)**: `/workspace/sr46_a3_v4_live_200.tar.gz` (`sha256=f18e72c9f24c343a8127eb5685c1ff0bc1e42f787439973c39ba7c05b0800b8e`, `206K`, `preflight.py` `PASS`).
- **Why Upgraded from `a3_v3` to `a3_v4` (`#aad67c1 #37/#38` & `#dbc99fe #25`)**:
  1. **Exact Live `w7880` Stack Baseline (`gd_a2 + host sac_full + A4 [scan_r32_u1_w1]`)**: Replaces the pre-`gd_a2`/`A4` `gd_g1h128` baseline in `a3_v3` with the exact live `1.2B` stack (`gd_a2` `sr19/sr53/sr70/sr72` + `sr43_sac_ckpt` `sac_full` + `inkling_static_sconv` `G2_BWD2=3` + `sr35_static_sconv_kv` + `inkling_sconv` pinned to `scan_r32_u1_w1` with `0` atomics).
  2. **Zero Import Side-Effects (`#dbc99fe #25` notes 2 & 3)**: Audited by `_IMPORT_AUDIT` right after import (`FAR_INPLACE=False, A3_PARTB_FUSED=False, ENABLE_SR20_A3=False, GL_DQ128=False, inkling_sconv.MODE=0, G2_EPILOGUE=False, USE_KV_SCONV=False`); `cache_size_limit` stays in `train.py`, never in `model.py`; no selector exceptions swallowed.
  3. **1.2B Runs FIRST (`a3_v4_live_200`) with 6-Arm 40-Step Warm `ABBA` + `FA3_DETERMINISTIC` Probe**:
     - `live_off_200` (`gd_a2_a4`, `sac_full`, `A3 off`, 200 cold steps -> step-200 warm checkpoint),
     - 6-arm 40-step warm `ABBA` (`steps 201..240`, `warmup_skip=10`): `warm40_off_A`, `warm40_a3_B`, `warm40_a3_C`, `warm40_off_D`, `warm40_a3det_E` (`FA3_DETERMINISTIC=True`), `warm40_a3det_F` (`FA3_DETERMINISTIC=True` rerun) — reporting `med_ms`, `peak_alloc_gb` & `peak_reserved_gb` (`MAX` over 8 ranks), `sd_l1_match`, rerun pairs (`A-D`, `B-C` vs `1.94e-04` live ceiling, `E-F`), and all cross pairs (`A-B, A-C, D-B, D-C` & `A-E, A-F, D-E, D-F`),
     - `live_a3_200` + `live_off_200_2` (200-step cold `ABA` on `1.2B`), followed by 200-step `ABA` on `520M`, `300M`, `130M`.

## 3. Host `step 41,980` (`70%`) Port Diff, `78/78` SM90a Cubin/SASS Audit & Wave-4 Composability (`sr-46/HOST_PORT_A3.patch` + `sr-46/a3_host_port/`)
- **`sr-46/HOST_PORT_A3.patch`** (`497` lines total, `git apply --check` `OK` onto `gd_a2 + A4`): touches ONLY `model.py` (`4` small hunks) + `inkling_attn_fused.py` (pure Area A3 far-field + `"gd_a2_a4_a3"` switch), plus standalone `sr46_a3_inplace_fusions.py` & `sr20_full_attn_bwd.py`. Zero changes at import; activates ONLY when `M.configure_kernel_set("gd_a2_a4_a3")` (or `inkling_attn_fused.set_a3_enabled(True)`) is called.
- **`sr-46/audit_a3_sm90_cubins.py` + `sr-46/audit_a3_sm90_cubins.json` (`78/78` SM90a cubins `PASS`)**:
  - Offline `GPUTarget("cuda", 90, 32)` + `cuobjdump -res-usage` + `nvdisasm` SASS audit across all 8 `@triton.jit` kernels in `sr46_a3_inplace_fusions.py` (`78` specializations across `130M`/`300M`/`520M`/`1.2B`): **`0` AST atomics, `0` PTX `atom.`/`red.`, `0` SASS `ATOM*`/`RED*`, `0 B` `STACK`/`LOCAL`, and `0` SASS `LDL`/`STL` spills** (`26–179` regs).
  - Verified clean `git apply` + `python3 -I` runtime composition (`imp_ok`, `gd_a2_a4_a3`, `sac_plus`, `sac_plus_keepres`, and `gd_a2_a4` rollback) alongside `@sr-59`'s `origin/sr-59/a10_w4_prod@9979c8c80` and `@sr-24`'s `origin/sr-24/a4-joint-v7`.
