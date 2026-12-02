# sr-56/d-inkling-msggate-dynsconv: Fused SM90 Triton Looped-Core `MessageGate` (+ Shared-QKV & Post-Gate `RMSNorm`) and Single-Kernel Triton `dyn_sconv` (Group D, `#b0ac77a` / `#8081b9c` Items 2 & 1b)

Drop-in SM90 Triton kernel modules for `/opt/start/arch/inkling_2_mini/model.py` (and `sr-10` / `sr-69` / `sr-60` / `sr-67` production `Inkling 2 Mini` `model.py`):

- **`inkling_msg_gate.py`** (`#8081b9c` Item 2): Fused SM90 Triton looped-core `MessageGate`, fused `MessageGate + RMSNorm`, and shared-`h_in` 3-way sliding `(Q, K, V)` `MessageGate + RMSNorm` (plus `patch_ckpt(inkling_ckpt)` for `sr-71/d-inkling-ckpt`).
- **`inkling_dyn_sconv.py`** (`#8081b9c` Item 1b): Single-kernel SM90 Triton 4-tap `<eos>`-isolated dynamic+static causal K/V short convolution (`dynamic_sconv` and direct `doc_start: int32[N]` `dyn_sconv_triton`).

## Drop-in Usage

```python
import model as M
import inkling_dyn_sconv
import inkling_msg_gate

# 1. Patch dynamic_sconv and looped-core MessageGate (+ Block Q/K/V + compile_blocks hook)
inkling_dyn_sconv.patch(M)
inkling_msg_gate.patch(M)

# 2. Optional: if also using sr-71/d-inkling-ckpt split checkpointing:
# import inkling_ckpt
# inkling_ckpt.patch(M)
# inkling_msg_gate.patch_ckpt(inkling_ckpt)

# Safe in EITHER order (patch before compile_blocks OR patch after compile_blocks):
M.compile_blocks()
```

Direct `doc_start: int32[N]` entry point (eliminating `same1, same2, same3` materialization):

```python
y = inkling_dyn_sconv.dyn_sconv_triton(x, dyn_in, static_w3, w_proj, doc_start, num_heads)
```

Fully composable with `sr-71/d-inkling-attnres`, `sr-71/d-inkling-ckpt`, `sr-54/d-inkling-static-sconv`, `sr-54/d-inkling-inplace-ce`, `sr-72/d-inkling-attn`, and `sr-48/inkling_split_band_attn`.

---

## Why & What Each Module Does

### 1. `inkling_msg_gate.py` (`#8081b9c` Item 2)

In `Inkling 2 Mini` (`3 + 3*6 + 3 = 24` logical visits, passes `2..3` of the 6-layer looped core = `12` core visits with messages), `_msg_gate_fn(h, m, w_down, w_forget, w_msg, eps)` runs **48 times in forward + 48 times in backward (+ 48 replays under full block checkpointing)**:
1. Every call allocates `torch.cat([nh, nm], dim=-1)` (`bf16[N, 2*D]`, `268 MiB` at `N=65,536, D=1024`).
2. Every call launches two skinny **FP32 SIMT SGEMMs** (`g @ w_forget.float().T` and `g @ w_msg.float().T` at `R = 32`) and materializes two full `[N, D]` FP32 gate buffers (`fg`, `mg`) in HBM (plus four skinny FP32 SGEMMs in backward).
3. On all `5` sliding core layers (`10` visits in passes `2..3` = `30/48` gates), `q_msg_gate`, `k_msg_gate`, and `v_msg_gate` share the **exact same `h_in`** and immediately feed `rms_norm_f32(..., self.input_layernorm, eps).to(bf16)`. On full-attention core visits and `mlp_msg_gate`, the FP32 gate output is also immediately consumed by `rms_norm_f32(..., layernorm, eps).to(bf16)` and never needed again.
4. Subtle `model.py` trap: `M.compile_blocks()` (`model.py:789`) overwrites `M._MSG_GATE = torch.compile(_msg_gate_fn)`. `inkling_msg_gate.patch(M)` wraps `M.compile_blocks` so patching works identically before or after `M.compile_blocks()`.

**Architecture of `inkling_msg_gate.py`:**
- **Zero `torch.cat` & Tensor-Core `w_down` projection:** Normalizes `nh` and `nm` in a single Triton RMSNorm kernel (`rstd` saved for backward) and computes `g` via BF16 Tensor-Core GEMMs (`nh @ w_down[:, :D].T + nm @ w_down[:, D:].T`). On sliding core visits, `nh = rms_norm(h_in)` is computed **once** and `[w_down_q; w_down_k; w_down_v]` (`[3*R, D]`) is projected in a single GEMM.
- **Register-resident `R <= 64` gate synthesis + fused post-gate `RMSNorm`:**
  - `_msggate_blend_rmsnorm_fwd_kernel`: holds `g[BLOCK_N, R]` in registers, tiles over `D`, computes `fg = tanh(g @ wf_t)` and `mg = tanh(g @ wm_t)` via IEEE-safe `_tanh_f32` (`|x|`-clamped `exp(-2|x|)` — zero NaN at arbitrarily large `|x|`), accumulates `sum(y^2)` in registers, and writes only `out = (y * rstd_y * ln_w).to(bf16)` (`fg`, `mg`, and `y` never touch HBM).
  - `_msggate_qkv_blend_rmsnorm_fwd_kernel`: fuses all three `(Q, K, V)` sliding message gates + `input_layernorm` in one kernel, loading `h_in[N, D]` and `ln1_w[D]` **once** instead of 3x.
  - Analytic Triton backward kernels (`_msggate_bwd_token_kernel`, `_msggate_qkv_bwd_token_kernel`, `_msggate_bwd_weight_kernel`) compute `dh_pre`, `dm_pre`, `dg`, `dln_w`, `dw_forget`, and `dw_msg` without materializing `[N, D]` `fg`/`mg`, using deterministic per-CTA partial sums (zero atomics).

### 2. `inkling_dyn_sconv.py` (`#8081b9c` Item 1b)

`sr-71/d-inkling-sconv` eliminated Inductor's `31 ms/call` fused V-RMSNorm reduction by wrapping `dynamic_sconv` in an eager custom op, leaving `~41 ms/step` of small FP32 `F.pad` + broadcast elementwise kernels across the 4 lags.
- `inkling_dyn_sconv.py` replaces the 4-lag forward and backward with single-pass SM90 Triton kernels (`_dyn_sconv_fwd_kernel`, `_dyn_sconv_bwd_kernel`, `_dyn_sconv_reduce_st_kernel`) behind opaque `torch.library.custom_op`s (`sr56::dyn_sconv_fwd` / `sr56::dyn_sconv_bwd` and `sr56::dyn_sconv_doc_fwd` / `sr56::dyn_sconv_doc_bwd`).
- Keeps `dyn_in @ w_proj.T` on cuBLAS BF16 Tensor Cores, computes `((sum_{lag=0..3} (w_st[lag] + w_dyn[n, h, lag]) * x[n-lag] * valid_lag + x[n]) / 3).to(out_dtype)` in registers, and reduces `d_dyn_w[N, KV, 4]` via warp/shared-memory reduction plus deterministic CTA partial reduction for `d_static_w[4, 1, C]` (zero atomics, supports both `same1..3` and `doc_start: int32[N]`).

---

## SM90 Cubin Register & Spill Audit (`sm90_compile.py` -> `sm90_cubin_report.json`)

Offline-compiled to Hopper `sm_90` cubins via `GPUTarget("cuda", 90, 32)` and audited with `cuobjdump -res-usage` across production and test shapes (`D in {64, 512, 768, 1024, 1280}`, `R in {16, 32}`, `KV in {2, 4, 8}`, `HD in {32, 64}`, `bf16` & `fp32`, `same1..3` & `doc_start`):

| Summary Metric | Value |
|---|---|
| Total SM90 cubin specializations audited | **98 / 98 PASS** |
| Max `STACK` bytes (`cuobjdump`) | **0 B** |
| Max `LOCAL` spill bytes (`cuobjdump`) | **0 B** |
| Max registers / thread (`cuobjdump`) | **233** (`<= 255` SM90 limit) |
| Max shared memory / CTA | **36,864 B** (`<= 228 KiB` SM90 limit) |
| `_dyn_sconv_{fwd,bwd}_kernel` (`KV=4, HD=64`) | `REG = 55–88`, `SHMEM = 0–2,048 B`, `STACK = 0`, `LOCAL = 0` |
| `_msggate_blend_rmsnorm_fwd_kernel` (`D=1024, R=32`) | `REG = 109`, `SHMEM = 8,192 B`, `STACK = 0`, `LOCAL = 0` |
| `_msggate_qkv_blend_rmsnorm_fwd_kernel` (`D=1024, R=32`) | `REG = 168`, `SHMEM = 24,576 B`, `STACK = 0`, `LOCAL = 0` |
| `_msggate_{qkv_,}bwd_{token,weight}_kernel` (`D=1024, R=32`) | `REG = 88–233`, `SHMEM = 8,192–36,864 B`, `STACK = 0`, `LOCAL = 0` |

---

## Equivalence Verification (`test_equiv.py` & `test_train_equiv.py`)

Verified in **both** `TRITON_INTERPRET=0` (CPU opaque `custom_op` path) and **`TRITON_INTERPRET=1`** (executing every actual `@triton.jit` kernel tile-by-tile against verbatim `/opt/start/arch/inkling_2_mini/model.py`):

1. **`test_dyn_sconv_unit` (`TRITON_INTERPRET=0` & `TRITON_INTERPRET=1`):**
   - **PASS** across `N in {1, 2, 3, 4, 5, 17, 64, 129}`, `bf16` & `fp32`, multi-document `<eos>` boundaries, and bitwise parity between `(same1, same2, same3)` and `doc_start: int32[N]` (`y`, `dx`, `ddyn`, `dst`, `dwproj`).
2. **`test_msg_gate_unit` (`TRITON_INTERPRET=0` & `TRITON_INTERPRET=1`):**
   - **PASS** across standalone `msg_gate`, fused `msg_gate_rmsnorm`, fused 3-way `msg_gate_qkv_rmsnorm`, `N in {1, 3, 17, 65}`, `D in {64, 128}`, `R in {16, 32}`, plus extreme saturation (`max |z| > 60`, zero NaN/Inf, isolated `_tanh_f32` max diff `<= 1.5e-5`).
3. **`test_full_model_and_compile_and_ckpt` (`TRITON_INTERPRET=0` & `TRITON_INTERPRET=1`):**
   - Full 12-layer (`24` logical visits, `3` loop passes, `checkpoint_loop=True`) `Inkling2Mini` forward + backward tested across:
     - `patch(M)` **before** `M.compile_blocks(backend="aot_eager")`
     - `patch(M)` **after** `M.compile_blocks(backend="aot_eager")`
     - `patch(M)` + `sr-71/d-inkling-ckpt` (`inkling_ckpt.patch(M)` + `inkling_msg_gate.patch_ckpt(inkling_ckpt)`, verified `split_visits = 18`)
   - `TRITON_INTERPRET=0`: `loss_diff = 6.719e-4` (**9.0x tighter** than `1e-4` weight jitter `6.050e-3`); all three compile/ckpt orderings agree bitwise with each other.
   - `TRITON_INTERPRET=1`: `loss_diff = 4.111e-3 < 6.050e-3` (`1e-4` jitter), `hidden_max_diff = 0.184 < 0.729` (`1e-4` jitter), `grad_max_diff = 1.224 < 4.916` (`1e-4` jitter); all three compile/ckpt orderings agree bitwise with each other.
4. **`test_train_equiv.py` (`train_equiv_custom_op_cpu.json` & `train_equiv_triton_interpret.json`):**
   - 16-step looped AdamW trajectory (`TRITON_INTERPRET=0`, `D=128, R=16, 24 visits`): `step0_diff = 1.369e-4`, `mean_trajectory_diff = 1.840e-2`, `final_diff = 3.886e-2` (inside `1e-4` jitter noise floor `max_diff = 1.698e-1`).
   - 4-step looped AdamW trajectory (`TRITON_INTERPRET=1`, `D=64, R=8, 24 visits`): `step0_diff = 8.50e-3`, `step1_diff = 3.84e-3` vs `1.24e-2` jitter, `step2_diff = 2.65e-2` vs `5.11e-2` jitter, `mean_trajectory_diff = 2.78e-2`.

## Files

- `inkling_msg_gate.py`: Fused SM90 Triton `MessageGate`, `MessageGate+RMSNorm`, 3-way sliding QKV `MessageGate+RMSNorm`, `patch(M)`, and `patch_ckpt(inkling_ckpt)`.
- `inkling_dyn_sconv.py`: Fused SM90 Triton 4-tap dynamic+static causal `sconv` (`patch(M)` and `dyn_sconv_triton`).
- `sm90_compile.py` & `sm90_cubin_report.json`: Offline `sm_90` cubin compilation and `cuobjdump -res-usage` zero-spill audit (98/98 PASS).
- `test_equiv.py`: Unit, saturation, compiled-block ordering, and `sr-71/d-inkling-ckpt` integration equivalence suite (`TRITON_INTERPRET=0` & `1`).
- `test_train_equiv.py`, `train_equiv_custom_op_cpu.json`, `train_equiv_triton_interpret.json`: Multi-step looped `Inkling2Mini` AdamW trajectory parity suite.
- `attempt.json`: Metadata record (`dev_access=0`).

Builds-on: `/opt/start/arch/inkling_2_mini`, `sr-71/d-inkling-sconv@b18446e6`, `sr-71/d-inkling-ckpt@73b740c7`.
