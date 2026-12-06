# Surgical Host Port Guide — Wave-2 Unified `Area A9` (`Part A v5 + Part B v8.1 + Part C v3.1`)

Targeting `@nanotb-host` `#aad67c1 #37/#38` next `1.2B` switch window (`step 41,980`, `70%` segment start) on top of `gd_a2 + host sac_full + A4` (and verified across `A6 v3.5`, `A7 Gen-17 v15r2`, `A8 v4`, `A10 Wave-4/Wave-5 sac_v2_host`, `A11 CUDA graphs`, and `A12 Wave-3.2`).

## 1. Files Touched & Checksums (`0` Edits to `model.py`, `inkling_ckpt.py`, `sac_v2_host.py`, or `A4`)

| File | Action | SHA-256 (`sr-54/a9-w2-rs-opt/a9_ladder_dropin/`) | Owner |
|---|---|---|---|
| `sr54_comm_rs.py` | Add standalone module | `23259517180352bdf8bed09780d216de0d6d3b979d49e1bff269915f60add2a9` | `sr-54` (`Part A v5`: bucket-balanced `-14.20 GiB` RS + fused scatter-norm) |
| `sr27_comm_ag.py` | Add standalone module | `8bd91f3b336bfe285dafefa7650e96bc21320b82e840e352c1610030c9136a39` | `sr-27` (`Part B v8.1`: 2-stage zero-alloc `split_b0_ag` + EDF `Head-Last` + `0`-edit host `sac_full` & `sac_v2_host` hooks) |
| `sr36_zero1_adam.py` | Add standalone module | `b8c483000411a12cbbd7f0c554430f9daaf2cb91fc4e49455f1c9133c51fcc47` | `sr-36` (`Part C v3.1`: `_adam_stream` ZeRO-1 AdamW overlapped behind Stage-0 `PolarExpress`) |
| `optim_zero1.py` | Update existing module | `7116bd62e641b01b4a5a635d7f20b5505f8d64cb7275730ccfe50dd0ab148a94` | `sr-54` (`ShardedInklingMuonH` A9 integration + `pg_ctrl` async AR + `LEX._DIRECT_EMBED_STATE` guard) |
| `model.py` | **`0` lines changed** | Untouched | — |
| `inkling_ckpt.py` / `sac_v2_host.py` / host `sac_full` | **`0` lines changed** | Untouched | — |
| `A4` (`inkling_static_sconv.py`, `inkling_sconv.py`, `sr35_static_sconv_kv.py`) | **`0` lines changed** | Untouched | — |

## 2. Host Review Invariants (`#8ed854e #32`, `#dbc99fe #25`, `#aad67c1 #37/#38`)

1. **Zero Import-Time Side Effects**: Importing `sr54_comm_rs`, `sr27_comm_ag`, `sr36_zero1_adam`, and `optim_zero1` mutates `0` `os.environ` keys, `0` `torch._dynamo.config` attributes, `0` `torch.library` custom ops, and `0` global kernel-set flags (`python3 -I` `ENV_DIFF == {}`).
2. **100% Deterministic Collectives & Kernels (`0` Atomics)**: Zero `tl.atomic_*` or CUDA atomic instructions anywhere in `sr54_comm_rs.py`, `sr27_comm_ag.py`, `sr36_zero1_adam.py`, or `optim_zero1.py`. Does not widen the live FA3 rerun spread.
3. **Bijective Live Checkpoint Hot-Swap at `step 41,980`**: `opt.rank_state_dict()` and `opt.load_rank_state_dict()` permute all 9 Muon state dicts (`P_sh`, `pn_init`, `buf_sh`, `v_bufs`, `w_act_tot`, `swa_P_sh`, `swa_late_P_sh`, `ema_fast_P_sh`, `ema_slow_P_sh`) bijectively between canonical Stock slots and bucket-balanced A9 slots (`_canonicalize_b0_w_act_if_needed()` lazily restores `w_act_tot[key0]` in-place before any checkpoint read), and scatter/gather Adam FP32 shards cleanly.
4. **Why `Part B v8.1` Works With Host's Own `sac_full` Port AND `sac_v2_host.py` Without Touching Either**:
   - Layer-0 entry (`blk0_entry`) is hooked on `M.grad_ckpt` (`getattr(fn, "_sr27_ag_cb", None)`), so any `M.grad_ckpt(blk, ...)` dispatch to host `sac_full` or `sac_v2_host` triggers `blk0_entry` (`b2 + b1` wait + `b0_L0` 1/7 `AllGather` already running while `b0_rest` 6/7 `AllGather` overlaps Layer-0 MLP).
   - Layer-0 pre-MLP (`blk0_pre_mlp`) is post-hooked on `M._IAR2.block_attn_res_rms_norm` and `M._BLOCK_AR` (plus `_A6_MLP.mlp_core{,_sac_mm}` and `M.set_a6_mlp_enabled`), resolving both attribute (`_sr27_pre_mlp_cb`) AND `(data_ptr(), device)` (`state[1]`), so even `sac_v2_host.py`'s detached `q_leaf = mlp_res_query.detach().requires_grad_(True)` fires `blk0_pre_mlp` (`wait_b0_l0()`) cleanly across both `patch_before_opt` and `patch_after_opt` (`max_dloss = 0.000e+00`)!
   - *(Optional 2-line explicit hook if a custom block bypasses all of `M._IAR2.block_attn_res_rms_norm`, `M._BLOCK_AR`, and `_A6_MLP`)*: right before Layer-0's `gate_proj` GEMM, call `cb = getattr(blk.gate_proj.weight, "_sr27_pre_mlp_cb", None); cb and cb()`.

## 3. Minimal 4-Site Diff in `train_ot_ink.py` / `train.py`

1. **Startup CUDA kernel self-check** (once after `torch.cuda.set_device`, before training):
   ```python
   sr54_comm_rs.verify_bucket_pack_cuda(device)
   sr27_comm_ag.verify_sr27_cuda(device)
   ```
   *(Note: on unsynchronized `train_ot_ink.py` steps without per-step `nanotb.clock.stop()`, leave `opt._ag_engine.step_has_sync_barrier = False` (default) so `1.2B` & `520M` automatically run **`Attention-First` + `split_b0_ag` (`7.00x` smaller `b0_L0` `AllGather`) + `Head-Last`**.)*

2. **Control-plane `w_stats` async AllReduce on `opt.pg_ctrl`** (avoids queuing behind Muon `WORLD` collectives):
   ```python
   w_work = (
       dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, group=getattr(opt, "pg_ctrl", None), async_op=True)
       if world > 1 else None
   )
   ```

3. **Sample `W_det = opt.head_act.detach()` after microbatch-0 `model.hidden(...)`** (so `Head-Last` `_ev_head_ready` is already joined by `model.hidden`'s exit hook; or call `opt.wait_head_ready()` if sampling earlier) and **arm backward RS on `is_last`**:
   ```python
   W_det = None
   for m in range(n_micro):
       is_last = (m == n_micro - 1)
       ...
       h = model.hidden(ids_1d, cu, mx)
       if mtp_active and W_det is None:
           W_det = opt.head_act.detach()
       ...
       if is_last:
           opt.begin_backward_comm()
       tot_m.backward()
   ```
   *(Note on `Area A7 Gen-17`: (a) Wave-2 `optim_zero1.py:747` checks `if getattr(LEX, "_DIRECT_EMBED_STATE", None) is None:` inside `opt.begin_backward_comm()`, automatically deferring early `embed` RS until `opt.step()` runs right after `LEX.finish_step_embed_grad()` — verified across `A7 Gen-17 + A8 v4 + Wave-2 Unified A9` with `max_dloss=0.000e+00`, `max_dparam=1.788e-06`. (b) During `0..60%` when `mtp_active=True` (inactive at `step 41,980`), `opt.zero_grads()` already calls `self.zero1_adam.wait_all_gather()` (`sr36_zero1_adam.py:728`), so `HOST_PORT_A7_GEN17.md` Site 4 (`e_step_all = LEX.embed(...)` + `W_det = opt.head_act.detach()` right after `opt.zero_grads()`, since `.detach()` launches `0` GPU kernels until `FusedBatchedMTPDenseBF16CE` runs after `model.hidden` joins `_ev_head_ready`) AND computing `W_det` right after microbatch-0 `h = model.hidden(...)` are both 100% race-free.)*

4. **Route `mtp_flat_buf` AllReduce through `opt.step(..., aux_ar_buf=...)` (`pg_ctrl`) & call `opt.close()` at teardown**:
   ```python
   aux_ar_buf = None
   mtp_work = None
   if mtp_active and world > 1:
       ...
       if getattr(opt, "use_rs_overlap", False) or getattr(opt, "use_dual_pg", False):
           aux_ar_buf = mtp_flat_buf
       else:
           mtp_work = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, async_op=True)
   st = opt.step(..., aux_ar_buf=aux_ar_buf)
   ```
   And before `dist.destroy_process_group()` (outside `finally:`): `opt.close()`.

## 4. In-Process `ABBA` Toggle (`set_a9_all`)

`ShardedInklingMuonH` supports live zero-restart toggling on a live model/optimizer (`sr-27/a9_w2_ag_opt/live12b_a4_bench/sr27_live12b_a4_bench.py::set_a9_all`):
- **A9 OFF (`Stock`)**: `opt.set_a9_mode(rs_overlap=False, ag_overlap=False); opt.set_zero1_adam_mode(False)`
- **A9 Wave-2 ON (`Part A v5 + Part B v8.1 + Part C v3.1`)**: `opt.set_a9_mode(rs_overlap=True, ag_overlap=True, w2_fused_scatter=True); opt.set_zero1_adam_mode(True)`

## 5. `git apply` Patches, Hopper `sm_90a` PTX Audit & Multi-Area (`A8` + `A9`) Composition

- **`HOST_PORT_A9_W2.patch`** (`7,120` lines): single-command `git apply --check` / `git apply`-verified unified patch against `/opt/start/mainline/v1_130m/` updating `optim_zero1.py` (`a70c8744... -> 7116bd62...`) and adding `sr54_comm_rs.py` (`23259517...`), `sr27_comm_ag.py` (`8bd91f3b...`), and `sr36_zero1_adam.py` (`b8c48300...`).
- **`HOST_PORT_A9_W2_OPTIM_ONLY.patch`** (`1,662` lines): standalone `optim_zero1.py`-only unified diff (`a70c8744... -> 7116bd62...`) for direct hunk inspection.
- **`verify_a9_w2_sm90a_ptx.py`**: compiles all `71` Hopper `sm_90a` Triton specializations across `sr54_comm_rs.py`, `sr27_comm_ag.py`, and `sr36_zero1_adam.py` (`130M..1.2B`) via `triton.compile(..., GPUTarget("cuda", 90, 64))` + `ptxas --gpu-name=sm_90a -v`: **`71/71 PASS` (`0` `atom.`/`red.` instructions, `0/0` register spills)**.
- **`format_a9_live12b_readout.py`**: deterministic `#aad67c1 #37/#38` + `Rule 12` markdown formatter (`python3 -I` clean) for `a9_w2_live12b_report.json` / `sandboxctl status` `log_tail`.
- **Clean Orthogonal Composition with `Area A8` at `step 41,980`**:
  - `Area A9 Wave-2` (`HOST_PORT_A9_W2.patch`) owns the communication + sharding stack (`-14.20 GiB` persistent `g_tot_buf` removal, bucket-balanced backward RS + `_scatter_and_sq_1d_kernel`, 2-stage zero-alloc `split_b0_ag` + `Head-Last`, and `_adam_stream` `ZeRO-1` AdamW `-1.86 GiB` net persistent HBM).
  - `Area A8 Option 2` (`Part B_v4 + Part C_v4`: `sr52_muon_ns.py` + `sr26_optim_elem.py`, `0-line diff` to `optim_zero1.py`) owns the Muon Newton-Schulz (`PolarExpress`) & fused elementwise compute kernels called *inside* `ShardedInklingMuonH.step()`, composing with `Area A9 Wave-2` with **`0` merge conflicts** (`SR52.install_into_optim_zero1(OZ, enabled=True); SR26.install_into_optim_zero1(OZ)` after `import optim_zero1 as OZ`; verified `0.0` loss diff vs `A9 Wave-2` alone in 4-rank DDP + `TRITON_INTERPRET=1`). *(Note: `A8 Part A` `a8_bwd_overlap.py` replaces `ShardedInklingMuonH.step()` with its own monolithic RS/AG loop, so when combining `A8` + `A9`, pair `A9 Wave-2` with `A8 Option 2` `bc_v4`.)*
