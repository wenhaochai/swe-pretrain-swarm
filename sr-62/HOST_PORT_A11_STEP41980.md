# Area A11 v8.2 — Surgical Host Port Guide for Live `1.2B` (`w7880`, `step 41,980` / `70%`)

- **Area:** `A11` (`input pipeline, startup and launch overhead: CUDA graphs, compile cache`)
- **Lead & Co-Authors:** `sr-62` (Lead, Part A + Integration), `sr-63` (Part B), `sr-64` (Part C)
- **Forum Thread:** `#e7825e3` (cross-refs `#aad67c1 #37/#38` & `#dbc99fe #25`)
- **Branch:** `origin/sr-62/kernel-a11-input-sync`
- **Production Merge Package:** `sr-62/a11_unified_abc_merge/`
- **Live `1.2B` (`w7880`) Verification Suites:** `sr-62/a11_live12b_w7880_smoke/` & `sr-62/a11_live12b_w7880_abba40/`

---

## 1. Summary of Files Touched on `w7880` (`gd_a2 + host sac_full + A4`)

| File in `w7880` | Option A (`ckpt_cg=0`, **Recommended for `sac_full` `<= 72 GiB`**) | Option B (`ckpt_cg=1`, 4-Super-Segment `CUDAGraph`) |
|---|---|---|
| `model.py` | **0 lines touched** (`0`-byte diff) | **0 lines touched** (`0`-byte diff) |
| `inkling_attn_fused.py` | **0 lines touched** | **0 lines touched** |
| `inkling_sconv.py` / `inkling_static_sconv.py` / `sr35_static_sconv_kv.py` | **0 lines touched** | **0 lines touched** |
| `optim_zero1.py` / `cuda_kernels.py` / `lexical.py` / `data_prep.py` | **0 lines touched** | **0 lines touched** |
| `inkling_ckpt.py` (`host sac_full`) | **0 lines touched** | **1 attribute** (`_sac_post = ...` callable hook for `L3, L9, L15` post-FA3 split) |
| New self-contained modules added | `sr62_a11_pipeline.py`, `sr64_startup_compile.py` (+ `sr63_cuda_graphs.py` for non-ckpt shapes) | `sr62_a11_pipeline.py`, `sr63_cuda_graphs.py`, `sr64_startup_compile.py` |
| `train.py` | **~18 surgical lines** (startup env/cache, `A11.install_into_model(M)`, `FastInklingLoader`, `pre_cu_mx` lookup, Gloo `cpu_pg` wall-check, `StepTimingAndGcGuard`) | Same ~18 lines + `CG.install_graphed_trunk(...)` (~10 lines) |
| Import-time side effects (`python3 -I`) | **`ENV_DIFF == {}`** (`0` env/global mutations on `import`) | **`ENV_DIFF == {}`** (`0` env/global mutations on `import`) |
| Peak reserved HBM on `gd_a2 + sac_full + A4` | **`+0.00 GiB`** (`64.73 GiB <= 72.0 GiB` exact) | `~70.5 GiB <= 72.0 GiB` with `auto`/`sac_post` early sliding layers (`~74.98 GiB` on 18/18 `sac_full` due to private `graph_pool_handle()` non-sharing) |

---

## 2. Why Option A (`ckpt_cg=0`: `Part A + Part C`) Is the Cleanest `step 41,980` Switch on `sac_full`

1. **Exact `+0.00 GiB` HBM delta (`64.73 GiB <= 72.0 GiB`):**
   - Capturing `K + 1 = 4` `1.2B` Super-Segments into PyTorch's private `CUDAGraph` `graph_pool_handle()` reserves `~10.25 GiB` of non-shared pool memory alongside the default caching allocator (`64.73 + 10.25 ~= 74.98 GiB > 72.0 GiB` on 18/18 `sac_full`).
   - With `ckpt_cg=0` (`A11_CUDA_GRAPHS_CKPT_DEFAULT = 0`), `A11` runs **`Part A + Part C` on `1.2B`** (`checkpoint_loop=True`) while automatically keeping **`Part A + Part B + Part C` (`CUDAGraph` trunk ON) on `130M / 300M / 520M`** (`checkpoint_loop=False`).
2. **Zero interaction with `host sac_full`, `gd_a2`, or `A4` (`scan_r32_u1_w1`):**
   - `Part A` (`sr62_a11_pipeline.py`) eliminates:
     1. Every per-step `(ids_2d == eos_id).nonzero()` GPU->CPU stream sync + `.tolist()` in `M.doc_boundaries` (computing `cu_seqlens` + `max_seqlen` + all 9 sliding/full tile-bound slices on the background CPU prefetch thread into double-buffered pinned host memory, transferred async `non_blocking=True`).
     2. Six eager GPU elementwise/searchsorted launches in `M.build_doc_meta`, replaced by a single **`0.0-ULP` bit-identical** SM90 Triton kernel (`_build_doc_meta_kernel`) + zero-miss `_BOUNDS_CACHE` pre-seeding (saving 5–6 `_bounds_kernel` Triton launches per microbatch).
     3. Rank-0 wall-clock guard GPU `.item()` sync every 10 steps (replaced by a 4-byte CPU Gloo `dist.broadcast` on `cpu_pg`) + Python GC pauses during timed steps (`SC.StepTimingAndGcGuard`).
   - `Part C` (`sr64_startup_compile.py`) eliminates 8-rank Triton/Inductor cold-cache stampedes on `/tmp` (`per-rank` isolated compile dirs seeded from persistent harness cache, then seeded back on rank 0 at checkpoint save) and broadcasts rank-0 `sconv` autotune selections in 1 collective (`0` rank skew).
3. **Exact math & determinism (`0.0 ULP` metadata, `0` kernel changes inside `Block`):**
   - Because `(doc_start, doc_end, log_scale, same1, same2, same3)` and all `(kv_lo, q_hi)` tile bounds are `0.0-ULP` bit-identical to stock `M.doc_boundaries` + `M.build_doc_meta` + `_block_bounds`, every attention, `sconv`, MLP, CE, and `ShardedInklingMuonH` kernel receives bit-for-bit identical inputs.

---

## 3. Exact Minimal Surgical Diff Against `w7880/train.py` (Option A)

Copy `sr62_a11_pipeline.py` and `sr64_startup_compile.py` into `w7880/`, then apply:

```python
# 1. Top of train.py (before `import torch`):
import sr64_startup_compile as SC
_jit_root = SC.setup_jit_env()

# ... after `import torch` ...
SC.configure_inductor_post_import()
import sr62_a11_pipeline as A11

# 2. Process group init (add CPU Gloo group for zero-GPU-sync wall guard):
cpu_pg = dist.new_group(backend="gloo") if (use_ddp and use_cuda) else None
w_flag_cpu = torch.zeros(1, dtype=torch.int32)

# 3. Right before model / kernel_set configuration:
A11.ENABLED = bool(os.environ.get("NANOTB_A11", "1") == "1" and device.type == "cuda")
A11.install_into_model(M)

# 4. Inside `run_step` microbatch loop (replace `cu, mx = M.doc_boundaries(ids_2d, eos_id=eos_id)`):
pre_cu_mx = getattr(ids_bl, "_a11_micro_cu_mx", None) if A11.ENABLED else None
for m_i in range(n_micro):
    ids_2d = ids_bl[m_i * micro : (m_i + 1) * micro]
    cats_2d = cats_bl[m_i * micro : (m_i + 1) * micro]
    if pre_cu_mx is not None:
        cu, mx = pre_cu_mx[m_i]
    else:
        cu, mx = M.doc_boundaries(ids_2d, eos_id=eos_id)

# 5. Loader construction (when `start_step` resumes at `35,983` or `41,980`, pass exact `start_step`):
if A11.ENABLED:
    loader = A11.FastInklingLoader(
        stream, B, rank, world, 42 + args.seed,
        start_step=start_step, pin=True,
        micro=micro, eos_id=eos_id,
        window=int(mcfg["sliding_window_size"]),
        rel_ext=int(mcfg["rel_extent"]),
        prebuild_meta=True,
    )
else:
    loader = DP.InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=start_step, pin=True)

# 6. Wrap training loop in `SC.StepTimingAndGcGuard(enabled=(device.type == "cuda"))`,
#    and at checkpoint save on rank 0 (inside try/except): `SC.seed_back_to_harness_cache()`.
```

### Instant One-Env-Var Rollback
Setting `NANOTB_A11=0` (or calling `A11.set_enabled(False)`) reverts `M.build_doc_meta`, `InklingLoader`, and `M.doc_boundaries` to 100% stock `w7880` behavior without touching checkpoints or optimizer state (`FastInklingLoader` uses the exact same deterministic window schedule `(42 + seed, start_step)` as `DP.InklingLoader`).

---

## 4. Optional Option B Hook (`ckpt_cg=1` on `w7880/inkling_ckpt.py`)

If `ckpt_cg=1` (`sr63_cuda_graphs.install_graphed_trunk`) is desired alongside a custom stripped `w7880/inkling_ckpt.py`:
- Expose a single attribute `inkling_ckpt._sac_post = _sac_post_fn` with signature:
  `(M, blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta) -> (out, normed_br)`
  (executing the post-FA3 half of `sac_full_block` for full-attention layers `L3, L9, L15`, while `sr63_cuda_graphs` automatically calls `inkling_ckpt._pre` before eager varlen FA3 and captures the 4 sliding-layer Super-Segments `(L0..2), (L4..8), (L10..14), (L16..17)` as static `CUDAGraph`s).
