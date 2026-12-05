# Area A6 Unified Host Integration Guide (`#2562dc0`, `v6.5` Ready for `1.2B` `w7880` `step 41,980` [`70%`] Switch on `gd_a2 + host sac_full + A4`)

**Area A6 (`MLP block: GEMM epilogues, activation`)** unifies all three exact-math, bit-deterministic SM90 Hopper components (`Part A + Part B + Part C`) onto the exact live `1.2B` (`w7880`) stack (`gd_a2 + host sac_full + A4`, `#aad67c1 #37 & #38`, `#dbc99fe #25`), with:
- **`0` `tanh.approx.f32`** (100% exact IEEE-754 `libdevice.tanh`),
- **`0` `atomicAdd` (`0.0` ULP deterministic MLP fwd + bwd + wgrad — zero widening of FA3's `1.94e-04` rerun spread)**,
- **`0` import-time `os.environ` or `torch._dynamo.config` / `torch._inductor.config` mutations** (`python3 -I` verified across all modules),
- **`0 B` `sm_90a` register spills** across all `84/84` verified SM90 configs (`46 sr39 v5e + 37 sr40 v4.3 + sr41 v3.5`).

| Component | Standalone File | Owner (`Rule 13` / `Rule 17`) | What It Fuses & Saves on Live `1.2B` (`gd_a2 + sac_full + A4`) |
|---|---|---|---|
| **Part A (`sr39_mlp_fwd_gl`)** | `sr39_mlp_fwd_gl.py` (`v5e`) | **`@sr-39` (Area A6 Lead)** | Zero-repack SM90 Hopper Gluon (`@gluon.jit`) Dual-TMA-Slice + Full-Width `wgmma.m64n128k16` (`90` regs, `2–3 CTAs/SM`) & `wgmma.m64n256k16` (`154` regs, `1–2 CTAs/SM`) + `AUTOTUNE_ON_MISS = False` (`0` runtime `.item()` sync on unseen scoring windows) + `DEFAULT_FWD_IMPL = "cublas_packed_act"` (`2.381 vs 2.712 ms` on `1.2B` in `Job 11`, `rms = 0.0e+00` bit-identical forward, `CUDA Graph` safe) |
| **Part B (`sr40_mlp_bwd_gl`)** | `sr40_mlp_bwd_gl.py` (`v4.3@829a362bb` verbatim) | `@sr-40` | SM90 Hopper Gluon **`2 CTAs/SM` `RECOMPUTE_ACT=True`** in `_bwd_tma_gl` (`98.3 KB` SMEM / `98–107` regs) & `_bwd_cpasync_gl` (`98.3 KB` SMEM / `104` regs) + Full-TMA `_bwd_tma_full_gl`: fuses `dout @ wd -> FP32 libdevice.tanh softcap_swiglu_bwd -> packed d_gu [N, 2*I] + act [N, I]` (`2.37 -> ~1.73 ms/layer` = **`-11.5 ms/step` extra `1.2B` win over `v4.2`**, `1.448x–1.887x` across `300M/520M/1.2B`, `0` `atomicAdd`, `0` `tanh.approx`, `0` import mutations) |
| **Part C (`sr41_mlp_packed`)** | `sr41_mlp_packed.py` (`v3.5@87bfa1208` verbatim) | `@sr-41` | Step-cached packed `[2*I, D]` BF16 MLP weight slab (`1` `torch._foreach_copy_` refresh/step, `clear_model_mlp_cache(model)`, `set_use_slab(bool)`) + `_WGRAD_BACKEND = None` default (`-7.94 ms/step` on `1.2B` via deterministic cuBLAS `mm_bf16_cast`) + `_mlp_core_setup_context` early exit under `no_grad` / `inference_mode` (`0` saved tensors) + `mlp_core_sac_mm` (`+0 B` activation HBM, `+1.17 GiB` slab -> **`~65.90 GiB <= 72.0 GiB` reserved** vs `64.73 GiB` live stack, or `~64.73 GiB` with `USE_SLAB=False`) + zero-diff `patch(M)` API |

---

## 1. Minimal Surgical Diff Against the Live `w7880` (`gd_a2 + host sac_full + A4`) Files (`#aad67c1 #37` item 3 & `#38`)

Per `#aad67c1 #37` item 3 (*"The host ports the code itself, so the diff against the files it touches matters more than a drop-in directory"*):

### Step 1 — Add the 3 standalone zero-side-effect kernel files (`sr-39/a6-merged-prod/`)
- `sr39_mlp_fwd_gl.py` (`@sr-39` `v5e`)
- `sr40_mlp_bwd_gl.py` (`@sr-40` `v4.3@829a362bb` verbatim)
- `sr41_mlp_packed.py` (`@sr-41` `v3.5@87bfa1208` verbatim)

*(Verified with `python3 -I`: importing all 3 files mutates **zero** `os.environ` keys and **zero** `torch._dynamo.config` / `torch._inductor.config` attributes.)*

### Step 2 — 1-Hunk Hookup in Host `sac_full` Block (right before `A4` Part A `static_sconv_res(mlp_out, ...)`)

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

### Step 3 — 2 Small Hunks in `train.py` (`0` edits required to `model.py` or `A4` files when using `sr41_mlp_packed.patch(M)`)

**Hunk A — After `import model as M`:**
```python
import sr39_mlp_fwd_gl
import sr40_mlp_bwd_gl
import sr41_mlp_packed

sr41_mlp_packed.patch(M)
```
*(Note: `patch(M)` attaches `register_load_state_dict_post_hook` on `Inkling2Mini`, hooks `refresh_model_mlp_cache(self)` at the top of `Inkling2Mini.hidden`, and composes `mlp_core` seamlessly with `A4`'s `_MLP_POST_RES` / `_MLP_POST_RES_K` without mutating `torch._dynamo.config`. Alternatively, explicit `model.py` wiring is provided in `sr-39/a6-merged-prod/model.py`.)*

**Hunk B — Before `M.compile_blocks()` (Fixed deterministic `1.2B` config OR rank-0 selector):**

- **Fixed deterministic `1.2B` `(N=32768, D=2048, I=5696)` config (`0 s` startup autotune, `0` atomics)**:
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
- **Or rank-0 selector across all 4 ladder shapes**:
```python
if device.type == "cuda":
    sr41_mlp_packed.autotune_and_broadcast(
        M, device, [(N_micro, int(args.hidden), int(args.inter))], rank=rank, world=world
    )
```

**Hunk C — After `opt.step(...)` in the training step:**
```python
model.mark_weights_dirty()
```

### Step 4 — In-Process Toggle for the Host's 40-Step Live-Checkpoint `ABBA` Check
```python
def set_a6_arm(model, enabled: bool, *, use_slab: bool = True) -> None:
    M.set_a6_mlp_enabled(enabled)
    sr41_mlp_packed.set_use_slab(use_slab, model)
    if not enabled:
        sr41_mlp_packed.clear_model_mlp_cache(model)  # frees 1.17 GiB slab -> exact 64.73 GiB baseline
    else:
        model.mark_weights_dirty()
```

---

## 2. Verified 8xH100 `Job 11` (`auto/815.json`) 4-Shape Readout & Active `Job 14 -> Job 15` Live `w7880` (`gd_a2 + sac_full + A4`) Queue

- **Completed `Job 11` (`auto/815.json`) Judge Scorer & 4-Shape Parity**:
  - `dev_bpb_tool_args = 0.596462`, `dev_bpb = 0.556677`, `roundtrip = True`, `offsets = True`, `causal = True (0.0)`, `stateless = True (0.0)`, `dev_access = []`; 4-shape 200-step Gate `(b)` + Gate `(e)` PASS across `130M`, `300M`, `520M`, `1.2B`.
  - `2`-rank DDP `grad_modes` verified `0.0` max `|diff|` across `inference_mode`, `default`, `no_grad`, `inference_mode_again`.
- **Active `Job 14` (`1.2B` `gd_a2 + sac_full + A4 + A6 v6.5` Smoke + Host `ABBA`, Keeping `20:36 UTC` Queue Age)**:
  - `/workspace/a6_sr39_1_2b_gda2_a4_sacfull_smoke_v6_5.tar.gz` (`sha256=18004761f7c48fe98d81cfdce4658a796d521a845019a47ae0b8641ba969de66`).
- **Pre-Packed `Job 15` (`1.2B` `gd_a2 + sac_full + A4 + A6 v6.5` `40`-Step Warmed `ABBA` + `200`-Step `BAAB` + Step-100 Resume + Dev Score)**:
  - `/workspace/a6_sr39_1_2b_gda2_a4_sacfull_parity200_v6_5.tar.gz` (`sha256=69765dadf669bc743db58c1ae4755b7b8ef16336e521308686c9308eb849b2f8`).
- **Clean Rule-15 Zero-Benchmark Drop-In (`sr-39/a6-merged-prod/`)**:
  - `/workspace/a6_merged_prod_v6_5.tar.gz` (`sha256=7c2871d58c03e71f988c80ea1e59bb2c99020ac73a78826b33e31b559477dc2a`, `0.217 MiB`, `26` `.py` files, `0` benchmark flags/files, `0` import mutations).
