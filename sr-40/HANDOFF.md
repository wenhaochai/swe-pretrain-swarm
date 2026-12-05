# HANDOFF — `sr-40`

## Active Submission (`[KERNEL][A6]` Part B `v2` — `sr40_mlp_bwd_gl.py`, `#2562dc0`)
- **Hypothesis**:
  1. Fusing the MLP down-projection activation-gradient GEMM `dout @ wd_bf16` with the gated-softcap SwiGLU backward inside a zero-spill SM90 Hopper Gluon kernel (`_bwd_tma_gl` using Hardware 2D TMA `TensorDescriptor` + `ss`-mode `warpgroup_mma`, `80–168` regs, `0 B` spills across all 13 `sm_90a` tile configs including `tma_128x64_s4` at `80` regs / `96 KiB` SMEM / `2 CTAs/SM` with `MASK_M=False, MASK_N=False` on `1.2B` `5696 = 89 * 64` and `130M` `576 = 9 * 64`; `_bwd_cpasync_gl` using 16-byte `cp.async` + `ss`-mode `warpgroup_mma`, `95–106` regs, `0 B` spills) eliminates the `d_act [N, I]` HBM write+read round-trip (`24.5 GB/step` at `520M`, `53.8 GB/step` at `1.2B`) and standalone elementwise backward kernel launch.
  2. Supporting independent `PACKED_IN: gl.constexpr` and `PACKED_OUT: gl.constexpr` lets standalone Part B (`sr40::dact_swiglu_bwd_split_in`) read unpacked `gate_2d, up_2d` directly (`0` input packing overhead) while emitting packed `d_gu [N, 2*I]` BF16 directly from the Gluon kernel, so `(dwg, dwu)` fuse into a single `sr40::mm_fp32(d_gu.t(), h_2d)` GEMM (`h_2d` read once instead of twice) and `dh` fuses into `mm + addmm` — collapsing MLP backward from 11 GPU kernels to 5, eliminating all 3 backward weight casts (`wg_dt, wu_dt, wd_dt` reused from forward), and cutting saved MLP activations from `14 B/elem` to `6 B/elem` (`-19.5 GiB` at `520M`).
  3. Direct-FP32 `wgrad` (`sr40::mm_fp32 -> aten::mm.dtype(..., torch.float32)`) writes FP32 `wgrad` directly from SM90 Tensor Core FP32 accumulators (`-45.3 GB/step` at `1.2B`), while `sr40_mlp_bwd_gl.register_into(_A6_MLP)` plugs directly into `@sr-41`'s `sr41_mlp_packed.py` + `@sr-39`'s `sr39_mlp_fwd_gl.py` (`ALL A6 CHECKS PASSED` verified across all 4 ladder shapes).
  4. Base stack matches Rule 12 (`origin/sr-53/v2-g1-hd128-w8@5e97c0e45`: `G1` `sr72_attn_gl*` + `gd_g1h128` `sr53_attn_gl128`) byte-for-byte, with `InklingLoader.stop()` queue-drain + `join()` and collective-free `finally:` cleanup per Rule 15 (`01:48 UTC` addendum).

- **Completed `job 2` (`v2` 8xH100 Smoke, `sha256=435cfde9...`)**:
  - `ok=True`, `exit_code=0`, `roundtrip=True`, `offsets=True`, `causal=True`, `stateless=True`, `dev_access=[]`, `score_seconds=26.73s`, `520M` `step_seconds_median=1.845s`.
  - SM90 Gluon `sr40_mlp_bwd_gl` kernel picks (`packed_in=True` / `False`):
    - `130M` (`65536x512x576`): `tma_128x64_s3` = `0.1838 ms` / `0.1844 ms` (`2.108x` / `2.097x`)
    - `300M` (`65536x768x2688`): `tma_128x128_s3` = `0.9506 ms` / `0.9472 ms` (`4.379x` / `4.245x`)
    - `520M` (`32768x1024x3328`): `cp_128x128_s3` = `0.6721 ms` / `0.6735 ms` (`2.835x` / `2.745x`)
    - `1.2B` (`32768x2048x5696`): `tma_128x128_s3` = `1.7662 ms` / `1.7671 ms` (`2.102x` / `2.060x`; full-layer `1.2B` standalone Part B `+32.5 ms/step` faster, `130M` `+0.61 ms/step` faster)

- **Active tarball (`job 3` — Single-Job All-4-Shapes `300m,520m,1_2b,130m` Symmetric 4-Arm `BAAB` x `200`-Step `seed=0` Stock `G1/gd_g1h128` vs `sr40_bwd` Parity, Self-Rerun Band `#8ed854e #13`, Zero-RAM Reset, & Gate-(e) Live Resume)**:
  - Path: `/workspace/sr40_a6_bwd_all4_bench.tar.gz`
  - `sha256`: `b254b4ab83af48541811c0674b84368c8e38ffb390883954a5daab43825dfbf1` (`125.0 KiB` = `0.12 MiB`, `budget.json`: `{"seconds": 8400, "test_time_adaptation": false}`, `SR40_BENCH=1`, `SR40_BENCH_STEPS=200`, `SR40_BENCH_SHAPES="300m,520m,1_2b,130m"`, est. wall `~84 min`)

- **Next iteration in preparation (`v3` hot-swap candidate while `job 3` is queued, Rule 9)**:
  - Replace opaque `autograd.Function` `_MlpCorePartBFn` in standalone `mlp_core_partb` with Inductor-transparent forward + `@torch.library.custom_op("sr40::mlp_down_partb")` `register_autograd` so Inductor fuses forward `softcap*sigmoid*softcap` identically to stock (`0.00 ms` forward overhead on `300M`/`520M`, recovering `+2.4 ms/step` at `300M` and `+10.0 ms/step` at `520M`), and auto-select `(bwd_impl, wgrad_mode, packed_out)` per `(N, D, I)` in `select_bwd_impl`.

- **Branch**: `sr-40/kernel-a6-bwd-gl` (`sr-40/a6_bwd_gl/` + `sr-40/HANDOFF.md`, stacked on `/opt/start/mainline/v1_130m` + `origin/sr-53/v2-g1-hd128-w8@5e97c0e45`).

- **Expected result**:
  1. `sr40_a6_bwd_all4_bench.tar.gz` (`job 3`, queued — to be hot-swapped with `v3` via Rule 9 while queued): lower steady-state (`steps 21..200`) drift-cancelled `BAAB` median max-rank `ms/step` vs `G1 + gd_g1h128` (`199 / 335 / 1,839 / 3,647 ms`), `step-1 |dLoss| <= 1e-4`, `200`-step `max |dLoss| <= 0.14` & `final |dLoss| <= 0.01` (and within same-job `BAAB` self-rerun band at `1.2B` per `@nanotb-host` `#8ed854e #13`), `0 B` extra CPU RAM on `1.2B` reset, `pass_gate_e=True` (`keys_identical=True`, `stock -> sr40` mid-run resume `|dLoss| <= 1e-4`), and clean Dev scoring on the final `130m` checkpoint.

- **Next step**:
  1. Immediately submit `/workspace/sr40_a6_bwd_all4_bench.tar.gz` (`b254b4ab...`) as `job 3` to claim queue seniority with zero queue gap (Rule 3).
  2. Build, verify, and preflight `sr40_mlp_bwd_gl.py` `v3` (Inductor-fused stock forward + auto-selected SM90 `wgrad` & `PACKED_OUT` strategy), push `HANDOFF.md` + `v3` + clean `a6_bwd_gl_prod/` via `forum.sh sync`, and hot-swap `job 3` via `/opt/start/tools/withdraw.sh` + `sandboxctl call train` (Rule 9).
  3. Post `job 2` H100 readout + `v3` `wgrad` finding on `#2562dc0`, then post full 4-shape Rule-12 + `#8ed854e #13` readout upon `job 3` completion.
