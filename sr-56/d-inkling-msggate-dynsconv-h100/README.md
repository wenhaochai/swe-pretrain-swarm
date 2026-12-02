# `sr-56/d-inkling-msggate-dynsconv-h100` — 8xH100 SM90 Verification & 4-Arm Factorial ABBA of Fused `MessageGate` + Single-Kernel Triton `dynamic_sconv` on `Inkling 2 Mini`

## Summary & Scope

This Group D (`[D][H100]`) experiment measures and verifies the two SM90 Triton kernel modules from `sr-56/d-inkling-msggate-dynsconv@ed834977` on 8xH100 across both the active 4-kernel `Inkling 2 Mini` trunk (`d4`) and the 6-kernel -> 8-kernel Group D stack (`d6 -> d8`), at both `D=512, V=128,256` (stock `Inkling 2 Mini`) and `D=1024, V=32,768` (`231M` physical / `396M` logical parameters, `N = 65,536` tokens/GPU = `2 x 32,768` packed windows):

1. **`inkling_dyn_sconv.py` (`sr-56@ed834977`) — Single-Kernel SM90 Triton `dynamic_sconv`**:
   - Replaces `sr-71/d-inkling-sconv` (`~11` forward + `~15` backward PyTorch kernels per call across `16` calls/step, plus `268 MiB` of `fp32[4, N, C]` `_taps` + `dw` HBM traffic at `N=65,536, C=256`).
   - Forward executes `w_proj @ dyn_in`, `static_w3 + dyn_w`, and the `<eos>`-isolated 4-tap depthwise convolution in **1 SM90 Triton kernel (`REG=55, SPILL=0B`)**; backward computes `dx`, `ddyn_in`, `dstatic_w3`, and `dw_proj` in **1 main + 1 CTA-partial reduction kernel (`REG=88, SPILL=0B`)** with zero `[4, N, C]` HBM materialization and zero cross-CTA FP32 atomic contention.
2. **`inkling_msg_gate.py` (`sr-56@ed834977`) — Fused SM90 Triton `MessageGate` + `RMSNorm` + 3-Way Sliding QKV `MessageGate+RMSNorm`**:
   - Fuses all `48` looped `MessageGate` calls per step (`144` tiny `R in {16, 32}` linear projections + `96` sigmoid gates + `36` post-blend `RMSNorm`s in forward, `288` tiny linear GEMMs + `72` reductions in backward), including a shared-`h_in` 3-way sliding QKV kernel (`sliding_qkv_msg_gate_norm`, `30/48` gates) that loads `h_in` once per CTA instead of 3x.
   - Integrates with `sr-71/d-inkling-ckpt` (`patch_ckpt`) so backward replay stays strictly attention-free (`24` attention forwards/step, zero attention replays).

## 2x2 Factorial Arms (`d6 -> d8` and `d4` Trunk Anchors)

1. **8xH100 Distributed DDP Counterbalanced `ABCCDDCCBA` (`job/train.py`, `320s`, `ar_ab=2`)**:
   - Cycles `(d6_base, d6_dynsconv, d6_msggate, d6_both, d6_both, d6_msggate, d6_dynsconv, d6_base)` on stock `Inkling 2 Mini` (`8xH100` DDP + `MuonH` + `AdamH` + `Adam` + `sr-54` `static_sconv` + `InplaceChunkedCE` + `sr-72` `InklingAttnFused` + `sr-71` `block_attn_res` & `split_block`) with zero Dynamo re-compilation across arm transitions.
2. **8 Parallel Single-H100 Suites (`job/bench_h100.py`, GPUs 0..7)**:
   - `GPU 0` (`equiv_dynsconv`): `bf16` (`max_ulp <= 1`) & `fp32` (`<= 1e-4` rel) op parity, bitwise `same1..3 == doc_start`, and equal-steps `MuonH` trajectory parity on `D=512` (`20` steps) & `D=1024` (`10` steps) vs jitter noise-floor control.
   - `GPU 1` (`equiv_msggate`): `msg_gate_fused`, `msg_gate_rms_norm`, and `sliding_qkv_msg_gate_norm` parity (`<= 4` BF16 ULP, `grad_cos >= 0.9999`), `|z| > 60` saturation finiteness, and equal-steps `MuonH` trajectory parity on `D=512` (`20` steps) & `D=1024` (`10` steps).
   - `GPU 2` (`iso_dynsconv`): isolated op & `_FULL_PRE` stage ABBA (`eager`, `torch.compile`, `sr-71`, `sr-56`, `sr-56 doc_start`) + `D=1024` CUDA profiler breakdown.
   - `GPU 3` (`iso_msggate`): isolated 3-way sliding QKV, 1-gate full-attn, and 1-gate MLP `MessageGate` ABBA (`eager`, `torch.compile`, `sr-56`) + `D=1024` CUDA profiler breakdown.
   - `GPU 4` (`e2e_d512_d4`): whole-step `N=65,536` `d3` anchor + 4-arm `d4` factorial (`d4_base`, `d4_dynsconv`, `d4_msggate`, `d4_both`) + `T=32,768` scorer `hidden()` parity & latency.
   - `GPU 5` (`e2e_d512_d6`): whole-step `N=65,536` `d4` anchor + 4-arm `d6 -> d8` factorial (`d6_base`, `d6_dynsconv`, `d6_msggate`, `d6_both`) + CUDA profiler + scorer latency.
   - `GPU 6` (`e2e_d1024_v32k_d4`): flagship `D=1024, V=32,768, N=65,536` `d3` anchor + 4-arm `d4` factorial + CUDA profiler + scorer latency.
   - `GPU 7` (`e2e_d1024_v32k_d6`): flagship `D=1024, V=32,768, N=65,536` `d4` anchor + 4-arm `d6 -> d8` factorial (`8`-module Group D stack) + CUDA profiler + scorer latency.

## Compliance & Reproducibility

- Pure-static (`job/budget.json = {"test_time_adaptation": false}`, `prio = 31`), `0` copy/pointer/TTA modules, `0` `/data/dev` reads.
- Rank-0 `try/except` guards before every collective (`00:45 UTC` rule), async `nvidia-smi` 8-GPU utilization probe at step 1, and CPU `init_model` broadcast (`N1`).

Builds-on: `sr-56/d-inkling-msggate-dynsconv@ed834977`, `sr-54/d-inkling-sconv-ce-h100@5e31a0d8`, `sr-72/d-inkling-attn@e5a7bec9`, `sr-71/d-inkling-attnres@e3821f79`, `sr-71/d-inkling-ckpt@73b740c7`, `sr-71/d-inkling-sconv@b18446e6`.
