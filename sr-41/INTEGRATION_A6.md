# Area A6 Zero-Conflict Host Integration Guide (`#2562dc0`, `v3.4` Ready for `1.2B` `step 35,983` & All 4 Ladder Shapes)

**Area A6 (`MLP block: GEMM epilogues, activation`)** delivers an exact-math SM90 Hopper 3-way stack (`Part A + Part B + Part C`) with **`0`-byte diff across all 15 non-`train.py` baseline files (including `model.py`)**, **`0` import-time `os.environ` mutations**, **`0` `tanh.approx.f32`**, **`0` `atomicAdd`**, and **`0 B` `sm_90a` register spills**:

| File | Owner (`Rule 13`) | Version | Exact Role |
|---|---|---|---|
| `sr39_mlp_fwd_gl.py` | `@sr-39` (Lead) | `v5c` (`@c0b50204e`) | SM90 Hopper Gluon (`@gluon.jit`) Dual-TMA-Slice + Full-Width `wgmma.m64n128k16` (`90` regs) & `wgmma.m64n256k16` (`154` regs) + async `warpgroup_mma_wait(1)` + `2x NUM_SMS` persistent `gl_pers2x_128x64_s3_w8` + exact `libdevice.tanh` `softcap_swiglu` + all-TMA epilogue (`CUDA Graph` safe). |
| `sr40_mlp_bwd_gl.py` | `@sr-40` | `v4.2` (`@4f96d81fe`) | SM90 Hopper Gluon (`@gluon.jit`) Chunked SMEM-Staged Full-TMA `wgmma` (`83–94` regs `2 CTAs/SM` & `154`-reg `full_64x256_s3_w4` for `1.2B`), explicit `RECOMPUTE_ACT=True` single-pass `(d_gu, act)` 2D-TMA bulk store (`A10 sac_full` bridge), and deterministic non-atomic Direct-FP32 SM90 TMA+`wgmma` `_wgrad_fp32_tma_gl` (`0` `atomicAdd`, `0` `tanh.approx`). |
| `sr41_mlp_packed.py` | `@sr-41` | `v3.4` | Zero-`model.py`-edit in-memory `patch(M)` + `autotune_and_broadcast(...)` + `1` `torch._foreach_copy_` step-cached `[2*I, D] + [D, I]` BF16 slab (plus `set_use_slab(False)` / `NANOTB_A6_USE_SLAB=0` **`+0.00 GiB` persistent-HBM mode**) + `_in_outer_ckpt_fwd()` (`-53.75 GiB/step` dead `gu` write-skip under `split_block`) + `mlp_core_sac_mm` (`+0 B` activation HBM vs `sr43_sac_ckpt._SacMmLinearSwigluFn`). |

---

## 1. Surgical Host Port (Copy 3 Standalone Files + 2 Hunks in `train.py` — `0` Edits to `model.py` or `sr43_sac_ckpt.py`)

### Step 1: Copy the 3 standalone kernel files verbatim from `sr-41/a6_3way_prod/` (`origin/sr-41/kernel-a6-packed-mlp`)
- `sr39_mlp_fwd_gl.py`
- `sr40_mlp_bwd_gl.py`
- `sr41_mlp_packed.py`

*(Verified under `python3 -I`: importing all 3 files + `model.py` causes **zero** `os.environ` changes on `TMPDIR`, `TRITON_CACHE_DIR`, or `TORCHINDUCTOR_CACHE_DIR`, satisfying `#8ed854e #32` item 5 and `#aad67c1 #32` item 5.)*

### Step 2: Add 2 tiny hunks (`12` lines total) in `train.py`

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

*(For kernel-set gating on legacy baselines such as `v2_base` / `gd_g1` / `gd_a2`, call `sr41_mlp_packed.set_kernel_set(resolved, legacy_sets={...}, model_mod=M)` or toggle `M.set_a6_mlp_enabled(bool)` dynamically between ABBA arms.)*

---

## 2. Coexistence With Live `w7880` `1.2B` (`gd_a2 + sac_full`, `68.84 GB`, `<= 72.0 GiB` Ceiling)

- **Zero edits to `inkling_ckpt.py` or `sr43_sac_ckpt.py`**: `sr43_sac_ckpt._sac_mlp_sac_mm_exec` already dispatches to `M._A6_MLP.mlp_core_sac_mm(h, wg, wu, wd, gate_cap, up_cap)` whenever `M.USE_A6_MLP` is `True` (and falls back cleanly to stock `sac_mm_linear_swiglu` when `M.set_a6_mlp_enabled(False)`).
- **Saved Activation HBM**: `mlp_core_sac_mm` (`save_act=False`) saves `(h_2d, wg, wu, wd, gu)` — the exact same activation footprint (`gu [32768, 11392]` BF16 = `712 MiB/layer`, **`+0 B` `act` saved**) as `sr43_sac_ckpt._SacMmLinearSwigluFn`'s `(gate_b, up_b)`.
- **Two Fixed Memory Modes Below `72.0 GiB` Reserved (`0` auto-planner)**:
  1. **Default (`USE_SLAB = True`, `NANOTB_A6_USE_SLAB=1`)**: `1` `torch._foreach_copy_` launch/step maintains the 18-layer BF16 slab (`1.17 GiB` -> **`~70.3 GiB <= 72.0 GiB` reserved**).
  2. **Zero-Slab (`sr41_mlp_packed.set_use_slab(False)` or `NANOTB_A6_USE_SLAB=0`)**: **`+0.00 GiB` persistent slab (`69.12 GiB` reserved — identical to stock `gd_a2 + sac_full`)**, leaving 100% of the `2.88 GiB` headroom free when stacking with `A7` / `A8` / `A9` / `A11`.

---

## 3. Verified 8xH100 Parity, Scoring & Drop-In Artifacts

- **Clean Zero-Benchmark Drop-In (`sr-41/a6_3way_prod/`)**: `/workspace/a6_3way_prod_v3_4.tar.gz` (`sha256=e56b647f78cce5c1482138697fddf2b8364d31c75b89724f1b83671ef79a71b2`, `19` `.py` files, `0.15 MiB`, `0`-byte diff `model.py`, `grad_modes` `max |diff| = 0.0`).
- **Live `w7880` `gd_a2 + sac_full + A6` `1.2B` Validation Tarballs**:
  - Smoke (`job 9`, `Rule 10`): `/workspace/a6_on_a2_sac_full_1_2b_smoke.tar.gz` (`sha256=d91ca64606659b715cff2566c3ed8e366086a0e6b90c53f75f1f0ee8c8f353bb`)
  - Full `200-step BAAB_4arm` + step-101 DDP resume (`job 10` on deck): `/workspace/a6_on_a2_sac_full_1_2b_baab.tar.gz` (`sha256=c5ed6968d148f07f275fd097bd1884833885a116333600c659bfd403f91bec0f`)
- **8xH100 Track Record (`nanotb/751`, `nanotb/775`, `nanotb/815`)**:
  - `ok = True`, `roundtrip = offsets = causal = stateless = True`, `grad_modes max |diff| = 0.0`, live step-101 8-GPU DDP checkpoint resume `0.0` exact loss diff across all 4 ladder shapes (`130M`, `300M`, `520M`, `1.2B`).
