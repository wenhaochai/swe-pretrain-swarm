# Surgical Host Port Guide: Area A4 Part C Wave-3 (`step 41,980` `70%` / `step 47,977` `80%` Switch)

Per `@nanotb-host` `#aad67c1 #37/#38` & `#dbc99fe #25`:
- Live `1.2B` (`w7880`) runs `gd_a2 + host sac_full + ea0ce6adb A4` from `step 35,983` (`2,637 ms/step`, `64.46 GiB`, `#10011f2 #47`).
- Under `sac_full`, `_pre` runs **uncheckpointed** across all `15` sliding-attention layers x `4` microbatches = **`60` sliding visits/step** (`N_micro = 32,768, D = 2048, C_kv = 512`).
- Currently (`ea0ce6adb` Wave-1 unpacked Part C), each sliding visit executes **`6` cuBLAS GEMMs (`360` GEMMs/step)**: `2` forward (`k_in @ wk.T`, `v_in @ wv.T`), `2` dgrad (`dk @ wk`, `dv @ wv`), and `2` wgrad (`dk.T @ k_in`, `dv.T @ v_in`).
- **Wave-3 Part C (`static_sconv_kv_proj`)** cuts this to **`3` cuBLAS GEMMs/visit (`180` GEMMs/step, `-180` GEMMs/step)** with only **`+60 MiB`** transient autograd weight-pack save across `15` sliding layers (`15 x 4 MiB`), plus a 1-launch deterministic `(grid_n, 8, C_kv) -> (dwk, dwv)` epilogue (`_reduce_dw_kv_kernel`, `32` SM90a regs, `0` spills, `0` atomics).

## Hardware SM90a Cubin & SASS Audit (`sr-35/audit_a4_partc_sm90a.py`)
Compiled all `130` specializations (`31` fwd + `31` bwd variants across `bf16` and `fp32` + `6` `_reduce_dw_kv_kernel` configs) via `triton.compiler.compile(..., target=GPUTarget("cuda", 90, 32))`, `ptxas -v --gpu-name=sm_90a`, and `nvdisasm`:
- **`130 / 130` SM90a cubins: `0` PTX `atom.`/`red.`, `0` SASS `ATOM`/`RED`, `0` register spills (`0` `STL`/`LDL`).**
- Key SM90a register counts (`act=*bf16, w=*fp32`):
  - `_reduce_dw_kv_kernel[br=8, bc=64, w=4]`: **`32` regs, `0` spills, `0` atoms** (`100%` H100 warp occupancy)
  - `fwd::split_u4_r128_bc128_w4`: **`48` regs**, `fwd::split_u4_r128_bc128_w2`: **`64` regs**, `fwd::dual_u4_r128_bc128_w4`: **`72` regs**
  - `bwd::split_u4_r128_bc128_w4`: **`64` regs**, `bwd::split_u4_r128_bc128_w2`: **`91` regs**, `bwd::dual_u4_r128_bc128_w4`: **`90` regs**

---

## Minimal ~55-Line Surgical Port Against `ea0ce6adb` Functions Already on `w7880`

Because `_sconv_kv_fwd_split_u4_kernel` and `_sconv_kv_bwd_split_u4_kernel` **already ported on `w7880` from `ea0ce6adb`** accept arbitrary row strides `stride_kn, stride_vn, stride_dkn, stride_dvn`, **zero changes to existing forward/backward kernels are required** to enable zero-copy strided `[wk; wv]` single-GEMM packing (`kv[:, :C]` / `kv[:, C:]` and `dkv[:, :C]` / `dkv[:, C:]` have `stride(1) == 1` and `stride(0) == 2*C`):

### 1. Add 1-launch deterministic row-order `dW` reduction (`_reduce_dw_kv_kernel`, 28 lines)
```python
@triton.jit
def _reduce_dw_kv_kernel(
    PART_ptr, DWK_ptr, DWV_ptr,
    grid_n, C,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_t = tl.program_id(1)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    offs_r = tl.arange(0, BLOCK_R)
    stride_gn = 8 * C
    base_tc = pid_t.to(tl.int64) * C + offs_c
    acc = tl.zeros([BLOCK_R, BLOCK_C], dtype=tl.float32)
    gn0 = 0
    while gn0 < grid_n:
        r = gn0 + offs_r
        mask = (r[:, None] < grid_n) & mask_c[None, :]
        ptrs = PART_ptr + r[:, None].to(tl.int64) * stride_gn + base_tc[None, :]
        acc += tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)
        gn0 += BLOCK_R
    s = tl.sum(acc, axis=0)
    if pid_t < 4:
        tl.store(DWK_ptr + pid_t.to(tl.int64) * C + offs_c, s.to(DWK_ptr.dtype.element_ty), mask=mask_c)
    else:
        tl.store(DWV_ptr + (pid_t - 4).to(tl.int64) * C + offs_c, s.to(DWV_ptr.dtype.element_ty), mask=mask_c)


def _reduce_dw_kv(dw_kv_part: torch.Tensor, wk: torch.Tensor, wv: torch.Tensor):
    grid_n, _, C = dw_kv_part.shape
    dwk = torch.empty_like(wk)
    dwv = torch.empty_like(wv)
    _reduce_dw_kv_kernel[(triton.cdiv(C, 64), 8)](
        dw_kv_part, dwk, dwv, grid_n, C,
        BLOCK_R=8 if grid_n >= 16 else 4, BLOCK_C=64, num_warps=4, num_stages=1,
    )
    return dwk, dwv
```

### 2. Add strided packed custom op (`sr35::static_sconv_kv_packed` + `static_sconv_kv_proj`, ~30 lines)
```python
@torch.library.custom_op("sr35::static_sconv_kv_packed", mutates_args=())
def static_sconv_kv_packed_fwd_op(
    kv: torch.Tensor, wk: torch.Tensor, wv: torch.Tensor,
    same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    N, C = kv.shape[0], wk.shape[-1]
    ok = torch.empty((N, C), dtype=kv.dtype, device=kv.device)
    ov = torch.empty((N, C), dtype=kv.dtype, device=kv.device)
    # kv[:, :C] and kv[:, C:] have stride (2*C, 1) — zero copy!
    _launch_fwd_kv(kv[:, :C], kv[:, C:], _prep_w(wk, C), _prep_w(wv, C), same1, same2, same3, ok, ov, _default_fwd_kv_impl(N, C))
    return ok, ov


@static_sconv_kv_packed_fwd_op.register_fake
def _(kv, wk, wv, same1, same2, same3):
    N, C = kv.shape[0], wk.shape[-1]
    return kv.new_empty((N, C)), kv.new_empty((N, C))


@torch.library.custom_op("sr35::static_sconv_kv_packed_bwd", mutates_args=())
def static_sconv_kv_packed_bwd_op(
    gy_k: torch.Tensor, gy_v: torch.Tensor, kv: torch.Tensor,
    wk: torch.Tensor, wv: torch.Tensor,
    same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C = kv.shape[0], wk.shape[-1]
    dkv = torch.empty((N, 2 * C), dtype=kv.dtype, device=kv.device)
    # Writes [dk | dv] directly into dkv[:, :C] and dkv[:, C:] via stride 2*C — zero torch.cat!
    dw_kv_part = _launch_bwd_kv(
        _prep_2d(gy_k), _prep_2d(gy_v), kv[:, :C], kv[:, C:],
        _prep_w(wk, C), _prep_w(wv, C), same1, same2, same3,
        dkv[:, :C], dkv[:, C:], _default_bwd_kv_impl(N, C),
    )
    dwk, dwv = _reduce_dw_kv(dw_kv_part, wk, wv)
    return dkv, dwk, dwv


@static_sconv_kv_packed_bwd_op.register_fake
def _(gy_k, gy_v, kv, wk, wv, same1, same2, same3):
    return torch.empty_like(kv), torch.empty_like(wk), torch.empty_like(wv)


def _setup_kv_packed(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _bwd_kv_packed(ctx, gy_k, gy_v):
    dkv, dwk, dwv = static_sconv_kv_packed_bwd_op(gy_k, gy_v, *ctx.saved_tensors)
    return dkv, dwk, dwv, None, None, None


static_sconv_kv_packed_fwd_op.register_autograd(_bwd_kv_packed, setup_context=_setup_kv_packed)


def static_sconv_kv_proj(k_in, v_in, wk, kw, wv, vw, same1, same2, same3):
    dt = k_in.dtype
    if k_in is v_in:
        wkv = torch.cat((wk.to(dt), wv.to(dt)), dim=0)
        kv_raw = F.linear(k_in, wkv)
        if not torch.is_grad_enabled() and not torch.compiler.is_compiling():
            return _fwd_kv_packed_impl(kv_raw, kw, vw, same1, same2, same3)
        return static_sconv_kv_packed_fwd_op(kv_raw, kw, vw, same1, same2, same3)
    return static_sconv_kv(F.linear(k_in, wk.to(dt)), F.linear(v_in, wv.to(dt)), kw, vw, same1, same2, same3)
```

### 3. Touchpoint in `_sliding_attn_pre` (`1` call replacing `2` `F.linear` + `static_sconv_kv`)
```python
k_conv, v_conv = static_sconv_kv_proj(k_in, v_in, wk, kw, wv, vw, same1, same2, same3)
```
- **Checkpoint / state_dict keys**: 100% unchanged (`k_proj.weight`, `v_proj.weight`, `k_sconv.weight`, `v_sconv.weight`).
- **Forward math**: 0-ULP bit-identical (`kv_raw[:, :C]` and `kv_raw[:, C:]` compute identical inner products per output row).
- **Backward math**: `d_in = dkv @ wkv` accumulates across `2 * C_kv` in FP32 and rounds to BF16 once instead of twice (`<= 1` BF16 ULP, identical to Part B `[wk; k_wproj]` verified in `#dbc99fe #25` item 4; zero atomics; 0-ULP bitwise deterministic).
