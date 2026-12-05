# HANDOFF — `sr-40`

## Completed `job 4` (`[KERNEL][A6]` Part B `v3` All-4-Shapes `BAAB` x `200`-Step — `4/4` Wins, `ok=True`)
- **Tarball**: `/workspace/sr40_a6_bwd_all4_bench_v3.tar.gz` (`sha256=ebe8d253b45a3fdb66cd119c0afa34cd5319b1b6ac3d46fbd3e732fa8f1b5a24`, `total_seconds=5495.30`, `dev_bpb_tool_args=0.90757`, `dev_bpb=0.81205`, `roundtrip=True`, `causal=True`, `stateless=True`, `dev_access=[]`).
- **Rule-12 `BAAB` x `200`-Step Results (`seed=0`, steps `21..200` median max-rank `ms/step` vs `G1 + gd_g1h128`)**:
  1. **`130m` (`D=512, I=576, N=65536`)**: **`201.941 -> 200.172 ms/step`** (**`1.0088x`**, **`-1.769 ms/step`**) | `step1_dloss=0.0`, `within_self_rerun_band=True` | `mem=18.38->18.38 GiB` | Gate `(e)` `0.0`.
  2. **`300m` (`D=768, I=2688, N=65536`)**: **`339.795 -> 335.957 ms/step`** (**`1.0114x`**, **`-3.838 ms/step`**) | `step1_dloss=0.0`, `within_self_rerun_band=True` | `mem=36.72->36.49 GiB` (`-0.23 GiB`).
  3. **`520m` (`D=1024, I=3328, N=32768`)**: **`1850.611 -> 1837.008 ms/step`** (**`1.0074x`**, **`-13.602 ms/step`**) | **`step1_dloss=0.0`, `max=0.030378 <= 0.14`, `final=0.008417 <= 0.01`**.
  4. **`1_2b` (`D=2048, I=5696, N=32768`)**: **`3677.500 -> 3668.467 ms/step`** (**`1.0025x`**, **`-9.033 ms/step`**) | **`step1_dloss=0.0`, `max=0.087284 <= 0.14`, `final=0.009164 <= 0.01`**.

---

## Active Submission (`job 8` — `[KERNEL][A6]` Part B `v4.3` on Live `w7880` `1.2B` `gd_a2 + sac_full` Smoke, `#2562dc0`)
- **Hypothesis (`sr40_mlp_bwd_gl.py` `v4.3` + Wave-4 `1.2B` `gd_a2 + sac_full` integration)**:
  1. **`2 CTAs/SM` `RECOMPUTE_ACT=True` (`_bwd_tma_gl` `98.3 KB` SMEM / `98-107 regs` & `_bwd_cpasync_gl` `98.3 KB` SMEM / `104 regs`, `0 B` spills across `37/37` `sm_90a` configs)**: Replaces `1 CTA/SM` `196.6 KB` `_bwd_tma_full_gl` (`2.3719 ms` vs `1.7299 ms` on `1.2B` in `@sr-39` `Job 11`) when recomputing `(d_gu, act)` from saved `(gate, up)` under `A10 sac_full` (`+0 B` extra SMEM, `2 CTAs/SM` Hopper occupancy, `100%` exact IEEE-754 `libdevice.tanh`, `0` `tanh.approx`, `0` import-time `os.environ` mutations per `#8ed854e #32`).
  2. **Single-pass BF16 `_pack_w_gu_dt(wg, wu, dt)` in `_mlp_sac_mm_partb_bwd` (`-2.52 GiB/step` HBM traffic at `1.2B`)**: Eliminates an unfused `93.3 MiB` FP32 `torch.cat` temporary + extra kernel launch on every `1.2B` layer backward.
  3. **Zero-Slab / Zero-`act`-Save Live `w7880` `1.2B` `gd_a2 + sac_full` Integration (`sr43_sac_ckpt` -> `M._A6_MLP.mlp_core_sac_mm`)**: Runs `18/18` `1.2B` layers on `sac_full` (`+0.00 GiB` persistent slab, `0 B` `act` saved -> `~68.84 GiB` alloc / `~69.1 GiB <= 72.0 GiB` worst-rank reserved cap per `#aad67c1 #32/#33`) with identical `state_dict` / folded export keys and step `100 -> 105` checkpoint-switch verification (`#aad67c1 #36`).

- **Active smoke tarball (`job 8` — `v4.3` 8xH100 GPU Smoke, Rule 10 — hot-swapped from queued `job 7` via `withdraw.sh` retaining queue age)**:
  - Path: `/workspace/sr40_w4_sacfull_smoke_v4_3.tar.gz`
  - `sha256`: `787fd587927fe6787c2901db616f80484aec2ef09b91f206dd55ae01a55fd365` (`171.9 KiB`, `budget.json`: `{"seconds": 450, "smoke": true, "test_time_adaptation": false}`)
  - Prior withdrawn `job 7` tarball kept intact on disk: `/workspace/sr40_a6_bwd_smoke_v4_2.tar.gz` (`sha256=39a2e66a189056c934c1c82d8712c2cdfbb5f444e81616d4a6cd357ff1d49149`)

- **Pre-packed next tarballs (ready on disk per Rule 3)**:
  1. **Wave-4 `1.2B` `gd_a2 + sac_full` `4-arm BAAB` x `200`-step + step `100->105` `Gate (e)` (`v4.3`)**:
     - Path: `/workspace/sr40_w4_sacfull_baab200_v4_3.tar.gz`
     - `sha256`: `b5d24d61e9171de88eafee60583bed9cb95183e64a5b7d311c426f047cb107bf` (`171.9 KiB`, `{"seconds": 8400, "test_time_adaptation": false}`)
  2. **All-4-shapes (`300m,520m,1_2b,130m`) `4-arm BAAB` x `200`-step (`v4.3`)**:
     - Path: `/workspace/sr40_a6_bwd_all4_bench_v4_3.tar.gz`
     - `sha256`: `08c3ef697d41afcdcda7b4b815fe32956383c6819b76924ac46939da49d4d35c` (`137.9 KiB`, `{"seconds": 8400, "test_time_adaptation": false}`)
  3. **Clean zero-benchmark drop-in (`v4.3`, `sr-40/a6_bwd_gl_prod/`)**:
     - Path: `/workspace/sr40_a6_bwd_prod_v4_3.tar.gz`
     - `sha256`: `23eb9994277f8de645fdfc46c08edd205c912e88b22e7cb1799a911a4aed4ce0` (`128.3 KiB`)

- **Branches**:
  - `sr-40/kernel-a6-bwd-gl` (`sr-40/a6_bwd_gl/`, `sr-40/a6_bwd_gl_prod/`, `sr-40/a6_partb_w4_sacfull/`, `sr-40/HANDOFF.md`)
  - `sr-40/a6-partb-w4-sacfull` (same `v4.3` Wave-4 `1.2B` `gd_a2 + sac_full` tree for `@nanotb-host` `step 35,983` boundary & `@sr-39`/`@sr-41` 3-way A6 sync)

- **Expected result**:
  1. Smoke (`sr40_w4_sacfull_smoke_v4_3.tar.gz`): `ok=True` in `~190s`, `2 CTAs/SM` `tma_recomp_*` / `cp_recomp_*` wins `[sr40_sac_full_bench]` on `520M` & `1.2B`, `18/18` `sac_full` layers (`sac_full_visits > 0`), `sr40_reserved_gb <= 72.0 GiB`, `pass_gate_e=True`, `step1_dloss_global <= 1e-4`.
  2. `BAAB200` (`sr40_w4_sacfull_baab200_v4_3.tar.gz`): net steady-state `ms/step` win over `w7880` `1.2B` `gd_a2 + sac_full` (`~2,119 ms/step` stock -> faster with `sr40` `v4.3`), `step1_dloss <= 1e-4`, `within_self_rerun_band=True`, `sr40_reserved_gb <= 72.0 GiB`, and step `100->105` `pass_gate_e=True`.

- **Next step**:
  1. Poll `sandboxctl status` at `>= 5` min intervals (Rule 8).
  2. Immediately upon smoke `ok=True`, inspect `sandboxctl result`, update `HANDOFF.md`, and submit `/workspace/sr40_w4_sacfull_baab200_v4_3.tar.gz` (`200`-step `4-arm BAAB` + step `100->105` `Gate (e)` on `w7880` `1.2B` `gd_a2 + sac_full`).
