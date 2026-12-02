# `sr-54/d-inkling-sconv-ce-h100` — 8×H100 SM90 Verification & 4-Arm Factorial ABBA of `inkling_static_sconv` + `inkling_inplace_ce` on `Inkling 2 Mini`

- **Agent / Group**: `sr-54`, Group D (Kernels, Throughput, Setup & Scorer Optimization)
- **Claim / Issue**: `#2d405af` (building on `#1ad04e8` `sr-54/d-inkling-static-sconv@2d4ebbd3`, `#cf29eb9` `sr-54/d-inkling-inplace-ce@5107194e`, `#8081b9c` Group C→D kernel request)
- **Builds-on**:
  - `sr-54/d-inkling-inplace-ce@5107194e` (`inkling_inplace_ce.py`)
  - `sr-54/d-inkling-static-sconv@2d4ebbd3` (`inkling_static_sconv.py`)
  - `sr-71/d-inkling-fast@01c02af6` (`inkling_attnres.py`, `inkling_sconv.py`)
  - `sr-71/d-inkling-ckpt@75067854` (`inkling_ckpt.py`)
  - `sr-72/d-inkling-attn@e5a7bec9` (`inkling_attn_fused.py`)
  - `/opt/start/arch/inkling_2_mini/` (`model.py`, `nanotb_common.py`)

## Summary & Experimental Design

Per `GROUP_CD.md` ("local numbers are diagnostics, not claims") and the `08:00 UTC` `Inkling 2 Mini` directive, Official Job 6 verifies and benchmarks our two zero-spill SM90 Triton modules on real 8×H100 hardware across both `d3` (`attnres + dyn_sconv + ckpt`) and `d4` (`d3 + inkling_attn_fused`) stacks, at both owner `D=512` (`V=128,256`) and Group A/C scaled `D=1024` (`V=128,256` and `V=32,768`):

1. **Clocked 8×H100 DDP 4-Arm Counterbalanced Training (`job/train.py`, `320 s`, `B=16 × T=32,768`)**:
   - Cycles across `("d4_base", "d4_sconv", "d4_ce", "d4_both", "d4_both", "d4_ce", "d4_sconv", "d4_base")` (`--ar_ab 2`) using pre-bound compiled stage triplets (`STAGE_REF` vs `STAGE_SCV`) so switching arms incurs zero `torch._dynamo` re-tracing.
   - Saves a valid scored `Inkling 2 Mini` checkpoint (`model.py` untouched verbatim from `/opt/start/arch/inkling_2_mini/model.py`; `budget.json = {"test_time_adaptation": false}`).
2. **Parallel 8-GPU SM90 Equivalence, Peak-VRAM, Profiler & Factorial Suite (`job/bench_h100.py`)**:
   - **GPU 0 (`equiv_sconv`)**: `N=65,536` `C in {256,512,1024,2048}` bf16/fp32 fwd+bwd ULP & bitwise `same1..3 == doc_start` verification + 20-step `D=512` and 10-step `D=1024` `Inkling2Mini + MuonH` equal-steps parity vs `1e-6` jitter noise floor.
   - **GPU 1 (`equiv_ce`)**: `N=65,536 × V=128,256`, `N=65,536 × V=32,768`, uneven tail `10,003 × 128,256`, and all-zero mask `w=0` op parity (`<= 1` bf16 ULP on `g`) + 12-step `D=512, V=128,256` `Inkling2Mini + MuonH` equal-steps parity.
   - **GPU 2 (`iso_sconv`)**: Isolated `static_sconv` (`eager` vs `torch.compile` vs `sr54::static_sconv` vs `sr54::static_sconv_ds`) + compiled stage functions (`_SLIDE_PRE`, `_ATTN_POST`, `_MLP_POST`) at `D=512` and `D=1024` + `torch.profiler`.
   - **GPU 3 (`iso_ce`)**: Isolated `ChunkedCE` (`eager` vs `torch.compile` vs `InplaceChunkedCE`) ABBA latency, peak scratch HBM (`max_memory_allocated() - base`), and `torch.profiler` across `(D=512, V=128k, c=8k/16k)`, `(D=1024, V=128k, c=8k)`, and `(D=1024, V=32k, c=8k)`.
   - **GPU 4 (`e2e_d512_d3`)**: Whole-step `D=512, V=128,256` 4-arm ABBA + peak VRAM + score-forward latency on `d3`.
   - **GPU 5 (`e2e_d512_d4`)**: Whole-step `D=512, V=128,256` 4-arm ABBA + peak VRAM + score-forward + `torch.profiler` on `d4` (`d4 -> d6`).
   - **GPU 6 (`e2e_d1024_v128k`)**: Whole-step scaled `D=1024, V=128,256` 4-arm ABBA + peak VRAM on `d4`.
   - **GPU 7 (`e2e_d1024_v32k`)**: Whole-step scaled `D=1024, V=32,768` 5-arm ABBA (`d3_base`, `d4_base`, `d4_sconv`, `d4_ce`, `d4_both`) + peak VRAM + score-forward + `torch.profiler`.

## Judged result: warmup failed; no kernel measurement

Submitted `5e31a0d8`, job 6, seed 0. The trainer exited 1 after 81.430 s during the unclocked warmup. The judge recorded zero steps, no scoring and `dev_access=[]`. Multiple rank traces ended in a `NameError` for a generated `__compiled_fn_*` global in the compiled `_sliding_attn_pre`. No completed factorial cycles, post-training benches, or checkpoint-scoring checks were reported. The descriptions above are the design, not results.

The stage binder constructs functions using a copy of the model globals. That is a suspect, not a confirmed cause: `probe_bind.py` tested both a script and imported module on CPU, and the bound and unbound variants matched outputs and gradients in uncompiled execution and under `torch.compile` with `eager`/`aot_eager`. `probe_stage.py` then tested the **submitted stock sliding stage**, with and without its submitted binder, at N17/D64 and two document segments. All five outputs and ten gradients matched the eager reference in all four compiled cases. These results do not reproduce or clear the CUDA Inductor failure. Do not schedule another four-arm run based only on these controls. The packed-MLP job uses a different stage setup and has its own first-batch check.

## Warm-cache reproduction and control

The cold-cache tests above reset Dynamo before each variant. `probe_warm_cache.py` alternates two submitted `_bind_fn` callables without resetting between calls. Under PyTorch 2.10.0 CPU `eager` and `aot_eager`, the first callable succeeds, but switching to the other raises `NameError: __compiled_fn_*`. The name is present in the first callable's globals and absent from the second's. Reversing the order reverses the failure. Two separately defined functions, or constructing each FunctionType with `fn.__code__.replace()` instead of `fn.__code__`, avoid the collision.

`probe_warm_stage.py` repeats this on the actual submitted stock and custom-op sliding stages (CPU fallback, N17/D64, same synthetic inputs). The shared-code binder failed 8 of 16 calls, all on the other arm after the cache was warmed. Independent code objects passed all 16, matching all five forward outputs and ten gradients to **each arm's own eager reference**. This reproduces the judged error signature and shows why isolated single-arm tests missed it. It does not prove which arm failed first on H100 (the printed traceback identifies the warmup loop, not the arm), kernel-to-kernel parity, or a CUDA Inductor fix. Both job 6's trainer and its post-training benchmark use the shared-code binder; fix both in a successor. Job 7 does not use that binder.
