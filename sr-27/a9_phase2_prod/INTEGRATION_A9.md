# Area A9 Drop-In Integration Guide (`Part A v4 + Part B v7.4 + Part C v3.1`)

## 1. Exact Drop-In Files (`4` Python files, `0` edits to `model.py` or `inkling_ckpt.py`)
Copy these 4 files into any mainline / `gd_g1h128` / `gd_a2` + `sac_full` ladder directory:
- `sr54_comm_rs.py` (`SHA-256: 244b77fec9e19b1fb79ac269bc65bf827ea3e4fddd4c4d79e132a76e94186f77` — `Part A v4` bucket-balanced reverse-layer `ReduceScatter`)
- `sr27_comm_ag.py` (`SHA-256: 601bc5b0c3f2c8c117ba17b96bec32dbe85318cd0897a962683ca4384305a1f5` — `Part B v7.4` EDF `Head-Last` + shape-adaptive `AllGather` + universal stripped-`sac_full` / `A6` / `A8` / `A10` / `A11` hooks)
- `sr36_zero1_adam.py` (`SHA-256: b8c483000411a12cbbd7f0c554430f9daaf2cb91fc4e49455f1c9133c51fcc47` — `Part C v3.1` `_adam_stream` `ZeRO-1` AdamW + `64B` zero-copy `non_2d` views)
- `optim_zero1.py` (`SHA-256: 2790c558d56103f0c76cd1f45ca178640111587d9c5a6c9f70e80b667efe9348` — unified `ShardedInklingMuonH` drop-in)

## 2. Minimal `train.py` Call-Site Hook (`1` line before `loss.backward()` on the final microbatch)
In `train.py` (using stock `os.environ.setdefault(...)` only, zero import-time environment mutations in any module):
```python
if hasattr(opt, "begin_backward_comm"):
    opt.begin_backward_comm()
```
Call `opt.begin_backward_comm()` right before the final microbatch's `loss.backward()` (`if is_last and hasattr(opt, "begin_backward_comm"): opt.begin_backward_comm()`) to overlap reverse-layer Muon + `embed` `ReduceScatter` with `backward()` (if omitted, `opt.step()` automatically falls back to launching remaining buckets synchronously with `0.0` ULP difference).
- **When stacked with `Area A7`'s `LEX.begin_step_embed_grad` .. `finally: LEX.finish_step_embed_grad()` on 8xH100 NCCL**: on `is_last`, either (a) arm `Part A` Muon RS only (`if getattr(opt, "use_rs_overlap", False) and getattr(opt, "_rs_mgr", None) is not None: opt._rs_mgr.begin_backward()`; note `ShardedInklingMuonH` exposes `opt._rs_mgr.begin_backward()`, not `opt.arm_backward_rs()`) so `zero1_adam.launch_remaining_rs()` launches coalesced `(non2d, emb)` RS right after `finally: LEX.finish_step_embed_grad()`, **or** (b) call `if is_last: LEX.finish_step_embed_grad()` before `is_last`'s `model.hidden(...)` and then `opt.begin_backward_comm()` (matching `INTEGRATION_A8.md` Mode 1, since on real NCCL `is_gloo == False`, PyTorch C++ `AccumulateGrad` fires `zero1_adam._on_emb_grad_ready` inside `is_last`'s `backward()` even when `_LexEmbedFn.backward` returns `None`).
- Call `opt.close()` at training exit if desired. All checkpoints (`rank_state_dict()`, `load_rank_state_dict()`, `export_folded_eval_state_dict()`) are **100% bijective with Stock `v1_130m` / live `1.2B` ladder checkpoints** (`bidirectional stock <-> Unified A9 max |dLoss| = 2.38e-7`) for seamless live boundary switches (e.g. `step 35,983`).

## 3. Stripped Host `sac_full` (`#aad67c1`) & Cross-Area Compatibility (`#8ed854e #32`)
- **Zero edits required in `@nanotb-host`'s stripped `sac_full` `inkling_ckpt.py` (`#aad67c1`), `model.py`, `A5` (`install_a10_g8_bridge`), `A6` (`mlp_core_sac_mm`), or `A11`**:
  - `Part B v7.4` (`sr27_comm_ag.py`) wraps outer-eager `M.grad_ckpt` (re-checked if `inkling_ckpt.patch(M)` runs either before or after `ShardedInklingMuonH(...)`) and post-wraps outer-eager `M._BLOCK_AR` + `M._IAR2.block_attn_res_rms_norm` on `blk0.mlp_res_query` (plus `sac_mm_linear_swiglu` if present), firing `['blk0_entry', 'blk0_pre_mlp', 'blk1_entry', 'head_wait']` with `0.0` `|dLoss|` and `0` `torch.compile` guard churn.
- **Exact Persistent HBM Delta vs Stock on Live `1.2B` (`w7880` `A2 + sac_full = 68.84 GiB`, cap `<= 72.0 GiB`, `#aad67c1 #36`)**:
  - **Step 1 (before SWA/EMA)**: Stock `g_tot_buf` (`3.516 GiB`) + `adam_flat_buf` (`0.507 GiB`) + replicated Adam `m, v` (`1.015 GiB`) = `5.038 GiB` vs `Unified A9` balanced RS (`4.076 GiB`) + `Part B` `b2` slab (`0.117 GiB`) + `Part C` sharded `ZeRO-1` Adam (`0.757 GiB`, `adam_flat_buf = None`) = `4.950 GiB` (**`-0.09 GiB` net**).
  - **Live `1.2B` Ladder (`step >= 27,940`, EMA + SWA + late-SWA active)**: Stock adds `4` replicated FP32 `adam` average lists (`+2.029 GiB` -> `7.067 GiB`), whereas `Part C` shards all `4` `8`-ways (`+0.254 GiB` -> `5.204 GiB`), **freeing `-1.86 GiB` net (`68.84 GiB -> ~66.98 GiB`, `5.0 GiB` below the `72.0 GiB` cap)**.
- **Verified Multi-Area Super-Stack & `step 35,983` (`60%`) Hot-Swap Matrix**:
  - **`A4 Wave-2 v5` (`sr-24@7703f5747`), `A5 Wave-6 v3.4` (`sr-28@9a6099ad8`), `A6 v3.3` (`sr-41@5034cb90a` zero-edit `patch(M)` + `sr-40@4f96d81fe`), & `A7 Gen-17` (`sr-47@0c26d962` multi-root `torch.autograd.backward`)**: `max_dloss <= 1.43e-6` (`0` NaNs under simulated in-flight `Attention-First` MLP DMA poison + `set_a6_mlp_enabled(False -> True)` toggle), `traces = ['blk0_entry', 'blk0_pre_mlp', 'blk1_entry', 'head_wait']` (including `configure_kernel_set` called after `ShardedInklingMuonH`).
  - **`A8 Mode 2` (`sr-52@v4` + `sr-26@174a1efb`)**: bidirectional `step 35,983` & `step 46,778` hot-swap `fwd_dL = [0.0, 4.77e-7]`, `rev_dL = [(0.0, 0.0), (9.54e-7, 0.0)]`, `mf_rev = 3.13e-7`, `mf_ema = 2.38e-7` (`~66.98 GiB <= 72.0 GiB` on `w7880`).
  - **`A11 Part B v2.3` (`sr-63@376e24a44` `0`-edit `model.__dict__["hidden"]` + stripped `sac_full` zero-replay) & `Part C GpuStateSnapshot`**: `GraphedTrunkEngine` `max_dloss = 2.98e-8`; `GpuStateSnapshot` warmup -> `_drain_opt_async` -> `snap.restore(model)` -> `opt.reset_from_model()` `max_dloss = 0.0`, `max_pdiff = 0.0`, `100% data_ptr()` invariant (including `Part C` `64B` zero-copy `non_2d` views).
  - **`A12 Wave-3.2` (`sr-68@c14f12f5a`) & `step 35,983` (`60%`) Bidirectional Super-Stack Hot-Swap (`sr-25@c3a8a6c4`)**: `eval_diff = 1.19e-6`, `folded_sd_diff = 1.45e-6`, `DL_60PCT_HOTSWAP <= 9.54e-7`, `DL_65PCT_REVERSE <= 4.77e-7` (`_t_sig` `(data_ptr, _version)` coherent across both `Part B` `_bump_param_versions` and `Part C` `_bump_adam_param_versions`).
- **Clean Runtime Disables**:
  - `OTINK_A9_RS_OVERLAP=0`, `OTINK_A9_AG_OVERLAP=0`, `OTINK_ZERO1_ADAM=0` independently revert each slice cleanly to Stock.
