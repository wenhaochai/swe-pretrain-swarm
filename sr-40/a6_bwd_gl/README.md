# `[KERNEL][A6]`: Part B (`sr-40`) SM90 Hopper Gluon Fused MLP Backward + Direct-FP32 `wgrad`

Exact-math SM90 Hopper kernel optimization for the Inkling 2 Mini gated-softcap MLP backward pass (`#2562dc0` Part B, strictly disjoint from `@sr-39` Part A `sr39_mlp_fwd_gl.py` and `@sr-41` Part C `sr41_mlp_packed.py`) stacked on top of `/opt/start/mainline/v1_130m` + `G1` (`sr72_attn_gl*` + `sr53_attn_gl128`).

## Summary of `sr40_mlp_bwd_gl.py`

1. **SM90 Hopper Gluon Fused `dout @ wd_bf16 -> softcap_swiglu_bwd` (`_bwd_tma_gl` & `_bwd_cpasync_gl`)**:
   - Uses Hopper `ss`-mode `warpgroup_mma` (`[BM, BN, BK] = [128, 64, 64]`, `[128, 128, 64]`, `[64, 64, 64]`, `STAGES=3`) fed by either Hardware 2D TMA (`cp.async.bulk.tensor.2d` + `mbarrier`, `80–100` regs, `0 B` spills) or 16-byte `cp.async.cg.shared.global` (`95–106` regs, `0 B` spills).
   - Stages exact BF16-rounded `da = (dout @ wd_bf16)` through dead `a_smem` (`0 B` extra SMEM) and iterates in `SUB` row-chunks with 128-bit vectorized `ld.global.v4.b32` / `st.global.v4.b32` loads/stores, computing exact IEEE-754 FP32 `libdevice.tanh` + `1 / (1 + exp(-g))` backward in-register.
   - Eliminates the `d_act [N, I]` HBM write + read round-trip (`53.8 GB/step` at `1.2B`, `24.5 GB/step` at `520M`) and standalone elementwise backward launch.
   - Auto-selects (`select_bwd_impl`, rank-0 broadcast) the fastest numerically-verified tile per `(D, I, packed_gu)` against `cublas + torch.compile` at startup.
2. **Direct-FP32 `wgrad` Epilogue (`sr40::mm_fp32` -> `aten::mm.dtype(..., torch.float32)`)**:
   - Writes FP32 `(dwg, dwu, dwd)` directly from SM90 Tensor Core FP32 accumulators, eliminating post-`mm` BF16 `wgrad` intermediates and `_to_copy` FP32 cast kernels (`45.3 GB/step` at `1.2B`) while preserving standard FP32 `nn.Parameter`s and `ShardedInklingMuonH` hooks.
3. **Dual Integration**:
   - **Plug-in for 3-way `A6` merge (`register_into(sr41_mlp_packed)`)**: registers `fused_dact_swiglu_bwd` and `fused_mlp_wgrad_fp32` (wrapped in opaque `@torch.library.custom_op`s with `.register_fake` for `AOTAutograd` / `FakeTensor` safety).
   - **Standalone Part B (`model.py` / `patch(M)`)**: leaves forward GEMMs 100% stock (`F.linear`), saves BF16 `(gate_b, up_b, act)` (`-57%` saved MLP intermediate bytes vs stock Inductor), and is `torch.inference_mode()` safe across all 4 ladder shapes (`130m`, `300m`, `520m`, `1_2b`).

## Verification

```bash
python3 test_sr40_mlp_bwd.py
python3 /opt/start/tools/preflight.py /workspace/sr40_a6_bwd \
  --train-args "--seq_len 1024 --layers 2 --batch 2 --micro 1"
```
