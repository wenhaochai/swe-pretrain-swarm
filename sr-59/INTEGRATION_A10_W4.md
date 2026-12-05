# Surgical Host Porting Guide: Area A10 Wave-4 onto Live `step 35,983` Stack (`gd_a2 + host sac_full + A4`)

Target window: **`step 41,980` (`70%` `1.2B` segment boundary)** (`#aad67c1 #37/#38`, `#dbc99fe #25`).

- **`model.py` diff**: **`0` bytes** (`100%` untouched).
- **`train.py` / `optim_zero1.py` / `cuda_kernels.py` / `A4` / `G1` / `A2` diff**: **`0` bytes** (`100%` untouched).
- **Import-time side effects**: **`0`** (`0` `os.environ` or `torch._dynamo.config` writes; verified under `python3 -I`).
- **`130M`, `300M`, `520M` (`checkpoint_loop=False`)**: **`100%` untouched** (`grad_ckpt` only runs inside `if self.checkpoint_loop:`).
- **Determinism (`#aad67c1 #38`)**: **`0` FP32 atomics, `0` reductions across CTAs**, `0.0` ULP bit-identical forward & backward vs `sac_full` (both with `M.G2_EPILOGUE=False` and `M.G2_EPILOGUE=True`).
- **Frozen Wave-3 branches (`Rule 17`)**: `origin/sr-59/a10_prod`, `origin/sr-59/a10-12b-ckpt-policy`, and `origin/sr-59/a10_all4_*_v11` remain untouched. Wave-4 lives on `origin/sr-59/a10_w4_prod` and `origin/sr-59/a10-w4-sac-plus`.

---

## Why Naive `_version`-Only Weight Caching Breaks `ShardedInklingMuonH` at Step 2+

In `optim_zero1.py:953`, `ShardedInklingMuonH.step()` updates all `902.6M` 2D trunk `nn.Linear` weights via:
```python
torch._foreach_copy_(self.muon_params, [t.view_as(p) for t, p in zip(full_list, self.muon_params)])
```
where `self.muon_params` updates `p.data` without incrementing `p._version` (`p._version == 0` for the entire training run!), while `opt.zero_grads()` (`optim_zero1.py:699-706`) sets `p.grad = None` at the start of every step.

Therefore, any BF16 weight cache that checks only `(p._version, p.data_ptr())` **freezes all Muon trunk weights at step-0 values starting from step 2**.

`_get_cached_weight(w, dt)` solves this in 12 lines with **zero allocations after microbatch 0 of step 1**:
1. Entry stores `[w_ref, ver, ptr, shape, had_grad, buf]`.
2. At microbatch `0` forward (`w.grad is None` while `had_grad == True` from the prior step's backward), `buf.copy_(w)` refreshes the existing BF16 buffer **in-place** (`0` allocator churn) and sets `had_grad = False`.
3. At microbatch `0` backward (`_mark_weight_grad_populated(w)`), once `w.grad` is allocated, `had_grad` flips to `True`.
4. Across microbatch `0` backward and microbatches `1, 2, 3` forward & backward (`7/8` of MLP/AttnPost uses and `3/4` of `_pre` uses), `buf` is reused with `0` casts.

---

## Minimal Port Option 1: `sac_plus_keepres` (~65 Lines onto Host `sac_full + A4`, `0` Replay)

Touches **only** the host's stripped `sac_full` checkpoint module (`sr43_sac_ckpt.py` / `inkling_ckpt.py`), adding **zero** recomputation and **zero** `saved_tensors_hooks`:

### 1. Step-Scoped BF16 Weight Cache + Direct In-Place FP32 `w.grad` Accumulation (`~50` lines)
```python
_W_CACHE: dict[int, list] = {}


def clear_weight_cache() -> None:
    _W_CACHE.clear()


def _evict_dead_weight(wid: int):
    def _cb(_ref):
        _W_CACHE.pop(wid, None)
    return _cb


def _get_cached_weight(w: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    if w.dtype == dt:
        return w
    wid = id(w)
    ver = w._version
    ptr = w.data_ptr()
    shp = w.shape
    ent = _W_CACHE.get(wid)
    if ent is not None and ent[0]() is w:
        need_refresh = (ent[1] != ver) or (ent[2] != ptr) or (ent[3] != shp) or (w.grad is None and ent[4])
        buf = ent[5]
        if not need_refresh and buf.dtype == dt and buf.device == w.device:
            return buf
        if buf.shape == shp and buf.dtype == dt and buf.device == w.device:
            with torch.no_grad():
                buf.copy_(w)
            ent[1] = ver
            ent[2] = ptr
            ent[4] = (w.grad is not None)
            return buf
    buf = w.detach().to(dtype=dt)
    _W_CACHE[wid] = [weakref.ref(w, _evict_dead_weight(wid)), ver, ptr, shp, (w.grad is not None), buf]
    return buf


def _accum_bf16_to_fp32_1d(g_flat: torch.Tensor, dw_bf16_flat: torch.Tensor) -> None:
    g_flat.add_(dw_bf16_flat.float())  # compiled via `torch.compile(..., dynamic=True)`


def _accum_or_return_grad(w: torch.Tensor | None, x2d: torch.Tensor, dy2d: torch.Tensor) -> torch.Tensor | None:
    if w is None or not w.requires_grad:
        return None
    if w.dtype == torch.float32:
        g = w.grad
        if g is None:
            g_new = torch.empty_like(w)
            _mm_wgrad(dy2d, x2d, out_dtype=torch.float32, out=g_new)
            w.grad = g_new
            ent = _W_CACHE.get(id(w))
            if ent is not None and ent[0]() is w:
                ent[4] = True
            return None
        if g.dtype == torch.float32 and g.is_contiguous():
            dw_bf16 = torch.mm(dy2d.t(), x2d)
            _ACCUM_BF16_TO_FP32_1D(g.view(-1), dw_bf16.view(-1))
            ent = _W_CACHE.get(id(w))
            if ent is not None and ent[0]() is w:
                ent[4] = True
            return None
    return _mm_wgrad(dy2d, x2d, out_dtype=w.dtype)
```
And wrap `_SLIDE_PRE` / `_FULL_PRE` `wq, wk, wv` with a zero-autograd-overhead `_BF16WeightView` (`F.linear(x, w_bf16)` in forward, `_accum_or_return_grad(w, x2d, dy2d)` in backward) so `wk`/`wv` inside `A4` Part B `dynamic_sconv_kv_proj` (`F.linear(kx2, kw.to(dt))`) also hit the cached BF16 tensor in `3/4` of microbatches (`0` changes to `inkling_sconv.py`).

### 2. Fused Backward Residual Bridge (`_ResBridge`, `~15` lines)
Replaces `residual = residual + out_scale * out_conv` with `_ResBridge.apply(residual, out_sconv_raw, out_scale)` (`ctx._acc` merges `dp` from `residual` and `d_out.float()` in-place in backward without writing `256 MiB` FP32 `d_res_raw` or running `768 MiB` C++ `AddBackward0`).

**What Option 1 eliminates per `1.2B` step (`4` microbatches × `18` layers)**:
- **`-33.5 GiB/step`** redundant FP32->BF16 weight-cast traffic (`7/8` of `781.0M` MLP/AttnPost params + `3/4` of `121.7M` `_pre` params).
- **`-34.9 GiB/step`** temporary `2.91 GiB` FP32 `d_w` allocations + `CopySlices` / `AccumulateGrad` passes across microbatches `0..3`.
- **`-63.0 GiB/step`** `AddBackward0` + FP32 `d_res_raw` traffic via `_ResBridge`.
- Peak reserved HBM on live `gd_a2 + sac_full + A4`: `~66.1 GiB <= 72.0 GiB` (`+1.69 GiB` persistent BF16 weight cache).

---

## Minimal Port Option 2: `sac_plus` (+`~45` Lines on Top of Option 1, `-4.50 GiB` Saved FP32 `residual` Storages)

Wraps **only** the compiled MLP pre-RMSNorm (`x_rms, inv_rms = _SAC_MLP_NORM(M, blk, mlp_branch, residual, msg, dt, blk.has_msg_gate)`) in `torch.autograd.graph.saved_tensors_hooks`:
- **When `residual` tensor is intercepted during pack**: drops the `256 MiB` `[32768, 2048]` FP32 `residual` storage immediately in forward (saving lightweight metadata `(h_mid, same1, same2, same3, attn_sconv_w, attn_scale, use_a4)` where `h_mid` is **already saved** by `_AttnPostSAC` — `0` extra saved bytes!).
- **During backward unpack**: reconstructs `residual` in one call (`M.static_sconv_res(attn_post_in, attn_sconv_w, same1, same2, same3, h_mid, a_sc)` when `M.G2_EPILOGUE` is active; **`0` GEMMs**, `<18 ms/step` across all 18 layers × 4 microbatches) and caches the reconstructed tensor once for both `RMSNorm` backward and `MsgGate` backward.
- **Peak reserved HBM on live `gd_a2 + A4`**: drops **`-4.50 GiB` (`+1.69 GiB` weight cache = `-2.81 GiB` net below `sac_full + A4`, `64.73 -> ~61.9 GiB`)**, leaving **`>10 GiB` headroom** below the `72.0 GiB` host cap for `step 41,980` cross-area integrations (`A3`, `A5`, `A7`, `A8`, `A9`).

---

## Reference Files (`origin/sr-59/a10_w4_prod`)
- `sr-59/a10_w4_prod/inkling_ckpt.py` (`13 KB`) — thin `grad_ckpt` dispatcher (`MODE = "sac_plus"`; `"sac_plus_keepres"`, `"sac_full"`, `"legacy_split"`).
- `sr-59/a10_w4_prod/sr43_sac_ckpt.py` (`50 KB`) — self-contained implementation of Options 1 & 2 (`0`-byte diff across all other 20 `.py` files vs `/opt/start/mainline/v1_130m`).
