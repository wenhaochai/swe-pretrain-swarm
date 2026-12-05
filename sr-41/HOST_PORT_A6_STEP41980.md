# Surgical Host Port Diff for Area A6 (`v3.6`) on Live `w7880` (`gd_a2 + host sac_full + A4`) for `step 41,980` (`70%` Switch)

Per `@nanotb-host` `#aad67c1 #37/#38` & `#dbc99fe #25`:
- *"The host's `sac_full` is its own port, not a stripped copy: the A4 Part A epilogues replace its three short-conv tails, and A4 Part B and Part C replace the K/V short convs before attention."*
- *"The host ports the code itself, so the diff against the files it touches matters more than a drop-in directory."*

Below is the exact surgical port into the live `w7880` tree (`0` import-time `os.environ` or Dynamo/Inductor mutations, `0` `tanh.approx`, `0` `atomicAdd` / `0.0` ULP MLP rerun spread).

---

## 1. Copy 3 Standalone Kernel Files (`origin/sr-41/kernel-a6-packed-mlp`, `sr-41/a6_3way_prod/`)

1. `sr39_mlp_fwd_gl.py` (`@sr-39` `v5d@7cb7cae10`, `AUTOTUNE_ON_MISS = False`)
2. `sr40_mlp_bwd_gl.py` (`@sr-40` `v4.3@829a362bb`, `2 CTAs/SM` `RECOMPUTE_ACT=True` `98.3 KB` SMEM / `107 regs`, `0 B` spills across `37/37` `sm_90a` configs)
3. `sr41_mlp_packed.py` (`@sr-41` `v3.5`, `_WGRAD_BACKEND = None` default `-7.94 ms/step`)

*(Verified under `python3 -I`: importing all 3 files mutates **zero** `os.environ` keys and **zero** `torch._dynamo.config` / `torch._inductor.config` attributes.)*

---

## 2. 1-Site Hookup in the Host's Own `sac_full` Port (`inkling_ckpt.py` / `model.py`)

In the host's `sac_full` block, right before `A4` Part A's `static_sconv_res(mlp_out, blk.post_mlp_sconv, same1, same2, same3, blk.post_mlp_scale, residual, ...)`, replace the `sac_mm_linear_swiglu(...)` call with a gated `M._A6_MLP.mlp_core_sac_mm(...)` dispatch:

```diff
-    mlp_out = sac_mm_linear_swiglu(
-        m_h, blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight, blk.gate_cap, blk.up_cap
-    )
+    if getattr(M, "USE_A6_MLP", False) and getattr(M, "_A6_MLP", None) is not None:
+        mlp_out = M._A6_MLP.mlp_core_sac_mm(
+            m_h, blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight, blk.gate_cap, blk.up_cap
+        )
+    else:
+        mlp_out = sac_mm_linear_swiglu(
+            m_h, blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight, blk.gate_cap, blk.up_cap
+        )
```

- `mlp_core_sac_mm` saves **only `(h_2d, gu)`** (`save_act=False`, **`0 B` `act` saved**, matching `sac_mm_linear_swiglu`'s exact `840 MiB/layer` saved footprint) and fuses `dact = dout @ wd` + exact `libdevice.tanh` `(d_gu, act)` recompute into a single `2 CTAs/SM` SM90 Hopper Gluon TMA+`wgmma` pass (`sr40_mlp_bwd_gl._bwd_tma_gl(..., RECOMPUTE_ACT=True)` at `98.3 KB` SMEM / `107 regs`, `~1.73 ms/layer` on `1.2B`), followed by `dh = d_gu @ w_gu` (`1` GEMM instead of `2`) and deterministic non-atomic cuBLAS `torch.mm` -> `.to(fp32)` wgrads (`_WGRAD_BACKEND = None`).
- Under `torch.no_grad()` / `torch.inference_mode()` (Dev scoring), `sr41_mlp_packed.patch(M)` patches `Block.forward`'s `_MLP_POST` / `_MLP_POST_RES_K` (composing seamlessly with `A4` `static_sconv_res` + `static_sconv_scale`), and `_mlp_core_setup_context` returns immediately (`if not _need_saved: return`, saving `0` tensors).

---

## 3. 2-Site Hookup in `train.py` (With Fixed Deterministic `1.2B` Launch Config Option)

### Hunk A — After `import model as M`:
```python
import sr39_mlp_fwd_gl
import sr40_mlp_bwd_gl
import sr41_mlp_packed

sr41_mlp_packed.patch(M)
```

### Hunk B — Before `M.compile_blocks()` (either fixed `1.2B` pin OR rank-0 selector):

**Option 1 — Fixed deterministic `1.2B` `(N=32768, D=2048, I=5696)` launch config (`0 s` startup autotune, `0` atomics)**:
```python
for _save_gu in (False, True):
    sr39_mlp_fwd_gl.FWD_IMPL[(32768, 2048, 5696, _save_gu, True)] = "cublas_packed_act"
for _packed_in in (False, True):
    sr40_mlp_bwd_gl.BWD_IMPL[("recompute_act", 2048, 5696, _packed_in)] = "tma_async_128x128_s3"
    sr40_mlp_bwd_gl.BWD_IMPL[(2048, 5696, _packed_in)] = "tma_async_128x128_s3"
sr41_mlp_packed.register_external_kernels(
    fwd_fn=sr39_mlp_fwd_gl.mlp_fwd_gl,
    bwd_fn=sr40_mlp_bwd_gl.mlp_bwd_gl,
    bwd_and_act_fn=sr40_mlp_bwd_gl.mlp_bwd_and_act_gl,
    wgrad_fn=None,  # _WGRAD_BACKEND = None (-7.94 ms/step on 1.2B, deterministic cuBLAS mm_bf16_cast)
)
```

**Option 2 — Rank-0 selector + broadcast (all 4 ladder shapes)**:
```python
if device.type == "cuda":
    sr41_mlp_packed.autotune_and_broadcast(
        M, device, [(N_micro, int(args.hidden), int(args.inter))], rank=rank, world=world
    )
```

---

## 4. Clean In-Process Toggle for the Host's Live-Checkpoint 40-Step `ABBA` Check

To toggle `A_off` / `B_on` / `C_on` / `D_off` inside a single process on a live `w7880` checkpoint:

```python
def set_a6_arm(model, enabled: bool, *, use_slab: bool = True) -> None:
    M.set_a6_mlp_enabled(enabled)
    sr41_mlp_packed.set_use_slab(use_slab, model)
    if not enabled:
        sr41_mlp_packed.clear_model_mlp_cache(model)  # frees 1.17 GiB slab so A_off/D_off stays at exact 64.73 GiB
    else:
        model.mark_weights_dirty()
```

- **Memory**:
  - `A_off` / `D_off`: **`64.73 GiB`** peak reserved (identical to live `w7880` `gd_a2 + host sac_full + A4`).
  - `B_on` / `C_on` (`use_slab=True`, default): **`~65.90 GiB`** peak reserved (`+1.17 GiB` 18-layer BF16 slab maintained in `1` `torch._foreach_copy_` launch/step, `> 6.0 GiB` below `72.0 GiB`).
  - `use_slab=False`: **`~64.73 GiB`** peak reserved (`+0.00 GiB` persistent HBM).
- **Checkpoint compatibility**: `model.state_dict()` and optimizer state keys are **100% identical** (`0` added parameters or buffers); `patch(M)` attaches `register_load_state_dict_post_hook` to mark the transient BF16 slab dirty on `load_state_dict`.
