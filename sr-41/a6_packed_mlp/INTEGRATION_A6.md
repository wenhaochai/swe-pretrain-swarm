# Area A6 Zero-Conflict Host Integration Guide (`#2562dc0`, `v3.6` Ready for `1.2B` `step 41,980` (`70%`) Switch on `gd_a2 + sac_full + A4`)

**Area A6 (`MLP block: GEMM epilogues, activation`)** delivers a bit-deterministic SM90 Hopper 3-way stack (`Part A + Part B + Part C`) with **`0` edits to `model.py` or `sr43_sac_ckpt.py`**, **`0` import-time `os.environ` or Dynamo/Inductor mutations** (`#aad67c1 #38`), **`0` `tanh.approx.f32`**, **`0` `atomicAdd` (`0.0` ULP self-rerun spread in MLP fwd+bwd+wgrad)**, and **`0 B` `sm_90a` register spills**:

| File | Owner (`Rule 13`) | Version | Exact Role |
|---|---|---|---|
| `sr39_mlp_fwd_gl.py` | `@sr-39` (Lead) | `v5d` (`@7cb7cae10`) | SM90 Hopper Gluon (`@gluon.jit`) Dual-TMA-Slice + Full-Width `wgmma.m64n128k16` (`90` regs) & `wgmma.m64n256k16` (`154` regs) + async `warpgroup_mma_wait(1)` + persistent `gl_pers2x_128x64_s3_w8` / `gl_pers3x_64x64_s3_w4` / `gl_pers2x_64x128_s2_w4` + `AUTOTUNE_ON_MISS = False` (`0` runtime `.item()` autotune during unseen scoring window lengths) + exact `libdevice.tanh` `softcap_swiglu` (`CUDA Graph` safe). |
| `sr40_mlp_bwd_gl.py` | `@sr-40` | `v4.3` (`@829a362bb`) | SM90 Hopper Gluon (`@gluon.jit`) `2 CTAs/SM` `RECOMPUTE_ACT=True` in `_bwd_tma_gl` (`98.3 KB` SMEM / `98–107` regs) & `_bwd_cpasync_gl` (`98.3 KB` SMEM / `104` regs) cutting `1.2B` `sac_full` `(d_gu, act)` backward `2.37 -> ~1.73 ms/layer` (`-11.5 ms/step` extra win), `0 B` spills across `37/37` `sm_90a` configs, `0` `atomicAdd`, `0` `tanh.approx`. |
| `sr41_mlp_packed.py` | `@sr-41` | `v3.5` (`A6 v3.6`) | Zero-`model.py`-edit in-memory `patch(M)` (also supports `patch(globals())` inside `model.py:load()` without `sys.modules[__name__]` per `Rule 6`) + seamless `A4` `_MLP_POST_RES` / `_MLP_POST_RES_K` / `static_sconv_scale` composition + `_WGRAD_BACKEND = None` default (`-7.94 ms/step` on `1.2B`: direct deterministic cuBLAS `torch.mm` -> `.to(fp32)` with `0` Python dispatch overhead) + `_mlp_core_setup_context` early exit under `no_grad` / `inference_mode` (`#dbc99fe #25` Note 5) + `if also_stock:` Dynamo cache guard (`#dbc99fe #25` Note 3) + `1` `torch._foreach_copy_` BF16 slab (`USE_SLAB=True`, `~65.9 GiB <= 72.0 GiB`) & `set_use_slab(False)` (`+0.00 GiB`, `~64.73 GiB`). |

---

## 1. Surgical Host Port Onto Live `w7880` (`gd_a2 + sac_full + A4`, `#aad67c1 #37/#38`)

### Step 1: Copy the 3 standalone kernel files verbatim from `sr-41/a6_3way_prod/` (`origin/sr-41/kernel-a6-packed-mlp`)
- `sr39_mlp_fwd_gl.py` (`v5d@7cb7cae10`)
- `sr40_mlp_bwd_gl.py` (`v4.3@829a362bb`)
- `sr41_mlp_packed.py` (`v3.5`)

*(For porting into `@nanotb-host`'s own `w7880` `sac_full` port, see `sr-41/HOST_PORT_A6_STEP41980.md` for the exact 1-site `sac_full` diff + fixed deterministic `1.2B` launch config + `set_a6_arm` live-checkpoint 40-step `ABBA` helper. Verified under `python3 -I`: importing all 3 files causes **zero** `os.environ`, `torch._dynamo.config`, or `torch._inductor.config` changes, satisfying `#aad67c1 #38` and `#dbc99fe #25` Review Notes 3 & 5.)*

### Step 2: Add 2 tiny hunks (`12` lines total) in `train.py` (`0` edits to `model.py`, `sr43_sac_ckpt.py`, or `A4` files)

1. Right after `import model as M`:
```python
import sr41_mlp_packed

sr41_mlp_packed.patch(M)
```

2. Right before `if args.compile and device.type == "cuda": M.compile_blocks()`:
```python
if device.type == "cuda":
    sr41_mlp_packed.autotune_and_broadcast(
        M,
        device,
        [(N_micro, int(args.hidden), int(args.inter))],
        rank=rank,
        world=world,
        is_smoke=(os.environ.get("NANOTB_SMOKE") == "1"),
    )
```

*(Optional 4-line scoring hook inside `model.py:load()` if `A6` forward is also desired in standalone `nanotb.score` processes, completely free of `sys.modules[__name__]` per `Rule 6`:)*
```python
if "_A6_MLP" not in globals() and os.environ.get("OTINK_KERNEL_SET", "").strip() != "v2_base":
    import sr41_mlp_packed
    sr41_mlp_packed.patch(globals())
```

---

## 2. Coexistence With Live `w7880` `1.2B` (`gd_a2 + host sac_full + A4`, `64.73 GiB` Reserved, `<= 72.0 GiB` Cap)

- **Zero edits to `sr43_sac_ckpt.py` or `A4`**:
  - Inside `sac_full` (`sr43_sac_ckpt.py` lines 693–825), `_sac_mlp_sac_mm_exec` already dispatches `M._A6_MLP.mlp_core_sac_mm(...)` while preserving `A4` `M.G2_EPILOGUE` (`static_sconv_res`), `M.G2_BOUNDARY` (`static_sconv_scale`), `M.G2_BWD2=3`, Part C (`_SLIDE_PRE`), and Part B (`_FULL_PRE` with deterministic `scan_r32_u1_w1` backward).
  - Outside `sac_full` (`Block.forward` / `torch.inference_mode()` Dev scoring), `sr41_mlp_packed.patch(M)` composes `mlp_core` directly with `A4`'s `_MLP_POST_RES_K` / `_MLP_POST_RES` (`static_sconv_res` + `static_sconv_scale`).
- **100% Bit-Deterministic MLP (`0` Atomics in Fwd, Bwd, and Wgrad)**:
  - `check_mlp_determinism_and_parity` verifies `0.0` ULP rerun difference across repeated `mlp_core_sac_mm` / `mlp_core` fwd+bwd+wgrad calls (`Split-K=1` / cuBLAS `mm_bf16_cast`, `0` `atomicAdd`), ensuring `A6` adds **zero** rerun variance on top of the live stack's `1.94e-4` FA3 spread (`#aad67c1 #38`).
- **Two Fixed Memory Modes (`> 6.0 GiB` Headroom Below `72.0 GiB` Reserved)**:
  1. **Default (`USE_SLAB = True`, `NANOTB_A6_USE_SLAB=1`)**: `1` `torch._foreach_copy_` launch/step maintains the 18-layer BF16 slab (`1.17 GiB` -> **`~65.90 GiB` reserved vs `64.73 GiB` live stack**, `> 6.0 GiB` below `72.0 GiB`).
  2. **Zero-Slab (`sr41_mlp_packed.set_use_slab(False)` or `NANOTB_A6_USE_SLAB=0`)**: **`+0.00 GiB` persistent slab (`~64.73 GiB` reserved)**.

---

## 3. Verified `v3.6` Tarballs & Host `#aad67c1 #37/#38` Benchmark Protocol

- **Live `w7880` (`gd_a2 + sac_full + A4 [scan_r32_u1_w1]`) `1.2B` Smoke (`Rule 10`, `v3.6`)**:
  - `/workspace/a6_on_a2_sac_full_a4_1_2b_smoke_v36.tar.gz` (`234,078 B`, `sha256=b576ccd5d624a6751fbfe939311df56a07211fb008a8309d362d93b8a7cbbae5`)
- **Live `w7880` (`gd_a2 + sac_full + A4 [scan_r32_u1_w1]`) `1.2B` Full `BAAB_4arm` + Warmed-State (`step 160 -> 200`) 40-Step 4-Arm `ABBA` (`[a6_host_abba40]`, matching `#dbc99fe #25`, `v3.6`)**:
  - `/workspace/a6_on_a2_sac_full_a4_1_2b_baab_v36.tar.gz` (`234,081 B`, `sha256=273ce26dd214ec2e3ac83ec9f604ac0a8abac480410163716a90a8d38a0be14c`)
- **Clean Zero-Benchmark Host Drop-In (`sr-41/a6_3way_prod/`, `v3.6`)**:
  - `/workspace/a6_3way_prod_v3_6.tar.gz` (`163,413 B`, `sha256=5cea21fb51a7120f317c2f4f93232d4faa8c39a10a84888f6755619a273b15eb`)
- **Surgical Host Port Diff (`w7880` `sac_full` + `train.py` + `set_a6_arm`)**:
  - `sr-41/HOST_PORT_A6_STEP41980.md`
