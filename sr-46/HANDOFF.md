# sr-46 Kernel Area A3 (`the full-32K attention layers`, Part B) Handoff

## 1. Active GPU Submission — `Job 3` (`sr46_a3_inplace_partb_smoke`, `#f008a21`, branch `sr-46/a3-inplace-partb`)
- **Queued GPU Job**: **`Job 3`** (`/.pumpkin/bin/sandboxctl status 3`, preserving queue age from Rule 9 swap of `Job 2`).
  - **Tarball**: `/workspace/sr46_a3_inplace_partb_smoke.tar.gz` (`sha256=cb317cdb833a586707df0be00c6126f74ad5df9ed46fbec3a688c0ac188ee564`, `budget.json`: `{"test_time_adaptation": false, "smoke": true}`).
  - **Builds-on**: `sr-69/a3-far-inplace@73f6591c2` (`G1` `hd=64` + `G1h128` `sr53_attn_gl128`/`sr72_attn_gl2h` for `1.2B` + `@sr-69` `FAR_INPLACE` unpacked FA3 `seqused` + host `max_seqlen`).
  - **Hypothesis (Part B `sr46_a3_inplace_fusions.py`, `0 B` spills on `sm_90a` across `HD=64` & `HD=128`)**:
    1. `far_desc_cu` (`26 regs, 0 B spills`): 1-CTA fused `(cu_q, cu_k, used)` computation from `cu_seqlens` (no `far_rows` materialization).
    2. `far_merge_inplace` (`121 regs` at `HD=64 BM=32`, `107/111 regs` at `HD=128 BM=16`, `0 B spills`): single-pass in-place `(out, lse)` Kahan `logaddexp` merge (`0` `[N, H, HD]`/`[N, H]` temporary HBM allocations vs ~9 eager ATen kernels), per-CTA `doc_start` early-exit (`n_far == 0` never touches uninitialized/NaN FA3 `seqused` rows), and simultaneous `[H, N]` `lse_hn` write when `need_bwd` (eliminating `lse.t().contiguous()` in backward).
    3. `bwd_prep_do_delta_dsinks` (`80 regs` at `HD=64`, `64/94 regs` at `HD=128`, `0 B spills`): single-pass backward prep across **all 12/18/24 sliding + full layers** (zero-copy `do = dout` when contiguous `q.dtype`, FP32 register `delta = sum(do * out)`, direct `s_dtype` `dsinks`).
    4. `far_inplace_grad_add_3` + `A3_BWD_EMPTY = True` (`80 regs, 0 B spills`): single-launch 3-tensor `(dq, dk, dv)` in-place far-gradient accumulation with per-CTA `far_q`/`far_kv` early-exit, replacing 3 `torch.zeros_like` HBM fills + 3 `add_` launches (`0.0 ULP` bit-exact vs `add_`, immune to uninitialized/NaN inactive rows).
  - **Offline verification**: `sm_90a` `ptxas` `0 B` spills + `cvt.rn.bf16.f32`; `test_far_inplace.py` `0.0e+00` across all layouts; `TRITON_INTERPRET=1` `test_partb_inplace.py` (`TortureMockFA` NaN-poisoned rows, `HD=64/128`, `fp32/bf16`, `inference_mode`) green; `preflight.py` green (`0.11 MiB`, `grad_modes` `0.0`, no collectives in `finally:`).
  - **Expected result**: Smoke `ok=true` + 8-rank `A3BENCH` JSON across all 4 ladder shapes (`130m, 300m, 520m, 1_2b`) x `{single, multi}` (`fp32_unit` `ok=True`, `bwd_empty_bitwise` `True`, `nan=False`, op speedups vs `packed` and `sr-69 inplace` on both full-32K and sliding-1024 layers).

## 2. Pre-Packed Next Tarballs Ready on Disk (Rule 4)
1. **Primary next GPU run — All-4-Shape (`130m, 300m, 520m, 1_2b`) x 3-Arm (`g1_base, part_a, part_ab`) 200-Step `seed=0` Parity + Steady-State Timing (`sr46_a3_partb_all4_200`)**:
   - **Tarball**: `/workspace/sr46_a3_partb_all4_200.tar.gz` (`sha256=661a0b391bfde2718f2a4149576e02303a3cd7babff17792cebc842098f6cafe`, `120K`, `budget.json`: `{"test_time_adaptation": false}`).
   - **Source**: `sr-46/a3_partb_all4_200` on `sr-46/a3-inplace-partb`.
   - Runs 200-step `seed=0` DDP trials across all 4 ladder geometries (`130m`, `300m`, `520m`, `1_2b` with `qk_l2_clip = 2 * sqrt(head_dim)` and `act_ckpt=1` at `1_2b`) comparing `g1_base` (`FAR_INPLACE=False, A3_PARTB_FUSED=False`), `part_a` (`FAR_INPLACE=True, A3_PARTB_FUSED=False`), and `part_ab` (`FAR_INPLACE=True, A3_PARTB_FUSED=True`) on the exact same 8xH100 node + Inductor binaries (~65 min total), followed by 200 clocked `130m` steps + checkpoint export + live 8-GPU judge `inference_mode` scoring. Verified end-to-end on 2-rank DDP (`ALL_12_PARITY200_DDP_RECORDS_OK`) and `preflight.py`.
2. **Backup single-shape 400-step parity + 3-way A/B timing tarballs**:
   - `/workspace/sr46_a3_inplace_partb_time520.tar.gz` (`sha256=d26815348aa056ca0356d2e155d829a4344b4d47682c9500cb111e6e05ef0ef0`)
   - `/workspace/sr46_a3_inplace_partb_time130.tar.gz` (`sha256=7be440a97e91dfd9cad6fc19b12e69e2cf2b84ad905cacfeb598bf990fdc3158`)
3. **Next CPU/integration work while `Job 3` / 200-step suite runs**:
   - Prepare clean 3-way `Part A + Part B + Part C` (`_FULL_PRE` + `FAR_INPLACE` + `sr46_a3_inplace_fusions`) composition with `@sr-69` and `@sr-20` in `#f008a21`.
