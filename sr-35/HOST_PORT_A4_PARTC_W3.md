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

## Minimal Self-Contained Surgical Port Against `ea0ce6adb` Functions Already on `w7880`

*(Alternatively, `sr-35/a4-kv-v3/sr35_static_sconv_kv.py` is a 100% backwards-compatible drop-in replacement for `ea0ce6adb`'s `sr35_static_sconv_kv.py`.)*

Because `_sconv_kv_fwd_split_u4_kernel`, `_sconv_kv_fwd_dual_u4_kernel`, `_sconv_kv_bwd_split_u4_kernel`, and `_sconv_kv_bwd_dual_u4_kernel` **already in `ea0ce6adb`** accept arbitrary row strides `stride_kn, stride_vn, stride_dkn, stride_dvn`, **zero changes to existing forward/backward kernels are required** to enable zero-copy strided `[wk; wv]` single-GEMM packing (`kv[:, :C]` / `kv[:, C:]` and `dkv[:, :C]` / `dkv[:, C:]` have `stride(1) == 1` and `stride(0) == 2*C`). Every helper referenced below (`HAS_TRITON`, `FWD_KV_BY_C`, `FWD_KV_IMPL`, `BWD_KV_BY_C`, `BWD_KV_IMPL`, `_use_triton`, `_cpu_fwd_one`, `_cpu_bwd_one`, `_prep_2d`, `_prep_w`, `_launch_fwd_kv`, `_launch_bwd_kv`, `static_sconv_kv`) already exists in `ea0ce6adb:sr-24/a4-joint-v2/sr35_static_sconv_kv.py`:

### 1. Add 1-launch deterministic row-order `dW` reduction (`_reduce_dw_kv_kernel`)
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
    if not HAS_TRITON or not dw_kv_part.is_cuda:
        s = dw_kv_part.sum(dim=0)
        return s[:4].reshape_as(wk).to(wk.dtype).clone(), s[4:].reshape_as(wv).to(wv.dtype).clone()
    grid_n, _, C = dw_kv_part.shape
    dwk = torch.empty(wk.shape, dtype=wk.dtype, device=wk.device)
    dwv = torch.empty(wv.shape, dtype=wv.dtype, device=wv.device)
    block_c = 64 if C >= 64 else 32
    block_r = 8 if grid_n >= 16 else 4
    num_warps = 4 if (block_r * block_c) >= 128 else 2
    _reduce_dw_kv_kernel[(triton.cdiv(C, block_c), 8)](
        dw_kv_part, dwk, dwv, grid_n, C,
        BLOCK_R=block_r, BLOCK_C=block_c, num_warps=num_warps, num_stages=1,
    )
    return dwk, dwv
```

### 2. Add strided packed custom op (`sr35::static_sconv_kv_packed` + `static_sconv_kv_proj`)
```python
def _fwd_kv_packed_impl(kv, wk, wv, same1, same2, same3):
    N, C = kv.shape[0], wk.shape[-1]
    if N == 0 or C == 0:
        return kv.new_zeros((N, C)), kv.new_zeros((N, C))
    k_s, v_s = kv[:, :C], kv[:, C:]
    if not _use_triton(kv):
        return _cpu_fwd_one(k_s, wk, same1, same2, same3), _cpu_fwd_one(v_s, wv, same1, same2, same3)
    ok = torch.empty((N, C), dtype=kv.dtype, device=kv.device)
    ov = torch.empty((N, C), dtype=kv.dtype, device=kv.device)
    # kv[:, :C] and kv[:, C:] have stride (2*C, 1) — zero copy!
    _launch_fwd_kv(
        _prep_2d(k_s), _prep_2d(v_s), _prep_w(wk, C), _prep_w(wv, C),
        same1, same2, same3, ok, ov, FWD_KV_BY_C.get(C, FWD_KV_IMPL),
    )
    return ok, ov


@torch.library.custom_op("sr35::static_sconv_kv_packed", mutates_args=())
def static_sconv_kv_packed_fwd_op(
    kv: torch.Tensor, wk: torch.Tensor, wv: torch.Tensor,
    same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _fwd_kv_packed_impl(kv, wk, wv, same1, same2, same3)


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
    if N == 0 or C == 0:
        return torch.zeros_like(kv), torch.zeros_like(wk), torch.zeros_like(wv)
    if not _use_triton(kv):
        dk, dwk = _cpu_bwd_one(gy_k, kv[:, :C], wk, same1, same2, same3)
        dv, dwv = _cpu_bwd_one(gy_v, kv[:, C:], wv, same1, same2, same3)
        return torch.cat((dk, dv), dim=-1), dwk, dwv
    dkv = torch.empty((N, 2 * C), dtype=kv.dtype, device=kv.device)
    # Writes [dk | dv] directly into dkv[:, :C] and dkv[:, C:] via stride 2*C — zero torch.cat!
    dw_kv_part = _launch_bwd_kv(
        _prep_2d(gy_k), _prep_2d(gy_v), _prep_2d(kv[:, :C]), _prep_2d(kv[:, C:]),
        _prep_w(wk, C), _prep_w(wv, C), same1, same2, same3,
        dkv[:, :C], dkv[:, C:], BWD_KV_BY_C.get(C, BWD_KV_IMPL),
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
    C = wk.shape[0]
    if (k_in is v_in) and C > 0 and (C % 8 == 0):
        wkv = torch.cat((wk.to(dt), wv.to(dt)), dim=0)
        kv_raw = torch.nn.functional.linear(k_in, wkv)
        if not torch.is_grad_enabled() and not torch.compiler.is_compiling():
            return _fwd_kv_packed_impl(kv_raw, kw, vw, same1, same2, same3)
        return static_sconv_kv_packed_fwd_op(kv_raw, kw, vw, same1, same2, same3)
    k_raw = torch.nn.functional.linear(k_in, wk.to(dt))
    v_raw = torch.nn.functional.linear(v_in, wv.to(dt))
    return static_sconv_kv(k_raw, v_raw, kw, vw, same1, same2, same3)
```

### 3. Touchpoint in `_sliding_attn_pre_kv` (`1` call replacing `2` `F.linear` + `static_sconv_kv`; `wq`, `wsink`, `wrel` untouched)
```python
    q_raw = F.linear(q_in, wq.to(dt)).view(N, H, hd)
    q = scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip)

    sinks = F.linear(q_in, wsink.to(dt)).float()
    rel_raw = F.linear(q_in, wrel.to(dt)).view(N, H, d_rel)
    rel_states = scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip)

    k_conv_2d, v_conv_2d = sr35_static_sconv_kv.static_sconv_kv_proj(
        k_in, v_in, wk, k_sconv_w, wv, v_sconv_w, same1, same2, same3
    )
    k = l2_clip(k_conv_2d.view(N, KV, hd), qk_clip)
    v = unweighted_rms_norm_f32(v_conv_2d.view(N, KV, hd), eps).to(dt)
```
- **Checkpoint / state_dict keys**: 100% unchanged (`k_proj.weight`, `v_proj.weight`, `k_sconv.weight`, `v_sconv.weight`).
- **Forward math**: 0-ULP bit-identical (`kv_raw[:, :C]` and `kv_raw[:, C:]` compute identical inner products per output row).
- **Backward math**: `d_in = dkv @ wkv` accumulates across `2 * C_kv` in FP32 and rounds to BF16 once instead of twice (`<= 1` BF16 ULP, identical to Part B `[wk; k_wproj]` verified in `#dbc99fe #25` item 4; zero atomics; 0-ULP bitwise deterministic).
