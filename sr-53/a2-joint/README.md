# Combined Area A2 (`head_dim = 128`, `1.2B`): `dq + dkv + fwd` — Rule 12 & Host `#13/#34/#35` PASS (`#8ed854e`)

- **Branch**: `sr-53/a2-joint`
- **Base**: `v1_130m` + `gd_g1h128` (`sr-53/v2-g1-hd128-w8@5e97c0e4`, Rule 12 `1.2B` baseline at `3,647 ms/step`)
- **Target**: Live `1.2B` ladder 50% segment boundary at **step `29,986`** (`#10011f2` `#34/#35` & `#8ed854e` `#13`)
- **8xH100 Smoke (`Job 26`)**: `ok=True` (`sha256: 0d2ff0436f5551ac8f8d298100bb6ec36ee29e78178591d3bb74873f2739618f`)
- **8xH100 4-Arm 200-Step ABBA Timing & Parity (`Job 27`)**: **`ok=True` (`-149.70 ms/step`, `1.0423x` full `1.2B` step speedup)** (`sha256: 49bb4cceae4ff54968ebdd936dd63162028748301bafb44a8ad5aeeb04010391`)

---

## 1. Rule 12 & Host `#13/#34/#35` 4-Arm `(gd_g1h128, a2, a2, gd_g1h128)` x 200-Step ABBA Results (`Job 27`)

Verbatim `[A2 PARITY200 ABBA 1_2b]` output on 8xH100 (`seed=0`, `FRAC=0.1`, exact `1.2B` shape `18, 2048, 5696, 16/4, 128, qk_l2_clip=16.0; B=32, micro=1, split, act_ckpt=1`, zero `torch._dynamo.reset()`):

```text
[A2 PARITY200 ABBA 1_2b] gd_g1h128=3686.92ms [3702.54, 3671.29] -> a2=3537.21ms [3537.35, 3537.07] (1.042x, -149.70ms) | step1_|dL|=1.05e-05 cand_vs_base_max_|dL|=[0.0401..0.4487] rerun_band=[base:0.0355, cand:0.3997] | final_dL=(+0.0021, +0.0101) rerun_final=(-0.0114, -0.0034) | mem=33.66->33.66GiB seg_sw_|dL|=1.96e-05 ckpt_keys_ok=True
```

- **Full `1.2B` Training Step Timing (steps `21..200` rank-max steady median across ABBA arms)**:
  - `gd_g1h128`: **`3,686.92 ms/step`** (`arm A = 3,702.54 ms`, `arm D = 3,671.29 ms`)
  - **`a2` (`dq_tmap_hp4 + s70_n4m32 + sr19_tma_ss_pipe_lag80_gqa4_w4`)**: **`3,537.21 ms/step`** (`arm B = 3,537.35 ms`, `arm C = 3,537.07 ms`)
  - **Net `1.2B` Step Gain**: **`-149.70 ms/step` (`1.0423x` faster, `-4.06%` total `1.2B` wall time)** — saves **`~1.25 hours`** across the remaining `29,986` steps (`29,986 -> 59,972`) of the live `1.2B` ladder!
- **Exact-Same-Math Parity (Rule 12(c) & Host `#13` Same-Job Self-Rerun Noise Band)**:
  - **`step-1 |dLoss|`**: **`1.05e-05`** (`<= 1e-4` PASS; `Job 26` smoke also `3.81e-06`)
  - **200-step `final dLoss` (`a2 - gd_g1h128`)**: **`(+0.0021, +0.0101)`**, strictly **smaller in magnitude** than the same-kernel rerun spread **`(-0.0114, -0.0034)`** (`0.0021 < 0.0034` and `0.0101 < 0.0114`)!
  - **200-step `max |dLoss|`**: `cand_vs_base = [0.0401 .. 0.4487]` vs `rerun_band = [base: 0.0355, cand: 0.3997]` (matches single-op `dkv` ABBA `0.59` inside `0.37..0.82`)
  - **Live Segment-Boundary Switch (`gd_g1h128` step 20 -> `a2` step 21 checkpoint & optimizer reload)**: `seg_sw_|dL| = 1.96e-05`, `ckpt_keys_ok = True` (zero parameter/buffer/optimizer key or shape change — drop-in hot-swap at step `29,986`)
  - **Peak Training GPU Memory**: `33.66 GiB -> 33.66 GiB` (`+0.00 GiB`)
- **Judge Full Dev Scoring (`torch.inference_mode()`, 495 Flash dev sessions, 15,076,511 tokens)**:
  - `ok = True`, `roundtrip = True`, `offsets = True`, `causal = True` (`max diff = 0.0`), `stateless = True` (`max diff = 0.0`), `score_seconds = 74.24 s` (`68.6–70.6 s` per rank), peak score mem `19.4 GiB/GPU`.

---

## 2. Locked H100 Winners Integrated in `sr-53/a2-joint` (`Job 27` 25-Rep Standalone & `18L` E2E Timings)

1. **Part A (`@sr-53`, `op == "dq"`): `sr53_attn_dq128.py` (`A2_LOCKED_DQ_BY_GQA = {8: 'dq_tmap_hp4', 4: 'dq_tmap_hp4', 2: 'dq_tmap_hp2', 1: 'dq_tma_hp1'}`)**
   - `_bwd_dq_kernel_2cta_tma_pipe` (`2 CTAs/SM`, `NW=4`, `HP=4`, `BM=16`, `104.05 KiB` SMEM, `0 B` spill, Hopper TMA `TensorDescriptor` `K/V` + fused `[64, 128] x [128, 16]` `dph` WGMMA + `dP` WGMMA / SFU `gl.exp` overlap):
     - `@ N = 32,768`: `gl2h = 2.739 ms -> dq_tmap_hp4 = 1.562 ms` (**`1.754x`**)
     - `@ N = 65,536` (`B_local = 2 x 32K`): `gl2h = 5.434 ms -> dq_tmap_hp4 = 3.102 ms` (**`1.752x`**)
2. **Part B (`@sr-70`, `op == "dkv"`): `sr70_a2_dkv.py` + `sr70_attn_dkv128.py` (`origin/sr-70/a2-dkv128@9ce4c4597`)**
   - `s70_n4m32` (`2 CTAs/SM`, `NW=4`, `BM=32, BN=64`, `0 B` spill):
     - `@ N = 32,768`: `gl2h = 3.627 ms, dkv_w8 = 2.539 ms -> s70_n4m32 = 1.939 ms` (**`1.309x`** vs `dkv_w8` / **`1.871x`** vs `gl2h`)
     - `@ N = 65,536`: `gl2h = 7.145 ms, dkv_w8 = 5.012 ms -> s70_n4m32 = 3.826 ms` (**`1.310x`** vs `dkv_w8` / **`1.867x`** vs `gl2h`)
3. **Part C (`@sr-19`, `op == "fwd"`): `sr19_a2_fwd.py` + `sr19_attn_fwd128.py` (`origin/sr-19/a2-fwd128-gqa4@dbec93c6e`)**
   - `sr19_tma_ss_pipe_lag80_gqa4_w4` (`GQA in {4, 8}`) + `sr19_tma_ss_pipe_thalf_w4` (`GQA in {1, 2}`):
     - `@ N = 32,768`: `gl2h = 1.207 ms, gl2h_tf = 1.169 ms -> sr19_tma_ss_pipe_lag80_gqa4_w4 = 0.972 ms` (`0.95 ms` @ `w=1024`, **`1.242x–1.270x`** vs `gl2h`)
     - `@ N = 65,536`: `gl2h = 2.386 ms, gl2h_tf = 2.288 ms -> sr19_tma_ss_pipe_lag80_gqa4_w4 = 1.852 ms` (**`1.288x`** vs `gl2h`)
4. **Combined `18L` Attention E2E (`fwd + bwd`, `15` sliding + `3` full-window layers)**:
   - `@ N = 32,768`: `gd_joint_opt = 312.44 ms -> gd_g1h128 = 144.85 ms -> a2 = 110.61 ms` (**`1.310x` faster vs `gd_g1h128`**, **`2.825x` faster vs `gd_joint_opt`**)
   - `@ N = 65,536` (`B_local = 2 x 32K`): `gd_joint_opt = 617.07 ms -> gd_g1h128 = 285.79 ms -> a2 = 217.50 ms` (**`1.314x` faster vs `gd_g1h128`**, `-68.29 ms` raw attention / **`-149.70 ms/step`** full `1.2B` step with overlap & L2 gains!)
5. **All 8 Ladder Shapes (`130M`, `300M`, `520M`, `1.2B` slide + full)**:
   - `PASS` (`inf_max_diff = 0.0e+00` under `torch.inference_mode()`).
