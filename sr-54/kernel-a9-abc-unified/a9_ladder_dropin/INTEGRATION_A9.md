# Area A9 (`#07bb46e`) — Unified Phase-2 Communication & Sharded Optimizer Drop-In (`Unified v10.2`)

## 1. Drop-In Files & Ownership (`Rule 13`)

Copy these **4 files** from `sr-54/kernel-a9-abc-unified/a9_ladder_dropin/` directly into any Phase-2 submission directory (`0` edits required inside `model.py` — `a9_ladder_dropin/model.py` has **0-byte diff** vs `/opt/start/mainline/v1_130m/model.py`, and `0` import-time `TRITON_CACHE_DIR` / `TMPDIR` overrides across all 4 files):

| Component | File | Owner (`Rule 13`) | `SHA-256` | What It Accelerates & Saves |
|---|---|---|---|---|
| **Part A v4** | `sr54_comm_rs.py` | `@sr-54` | `244b77fec9e19b1fb79ac269bc65bf827ea3e4fddd4c4d79e132a76e94186f77` | Reverse-layer bucketed FP32 `reduce_scatter_tensor` overlapped with `tot_m.backward()`, LPT bucket-balanced `8/8`-rank ZeRO-1 ownership (`5.07x -> 1.0304x` Stock RS bytes = **`-14.20 GiB` HBM & NVLink** at `1.2B`, **`-5.38 GiB`** at `520M`), 9-dict Stock `rank_state_dict` bijection, SM90 `64x64` `v4.b32` + `L1::evict_first` pack (`0` spills) |
| **Part B v7.3** | `sr27_comm_ag.py` | `@sr-27` | `8d6e32fcddef64e4bf58b780950436792d89641887f6d0a4747a099a140eef0e` | **`+0.00 GiB` HBM**, `0.0 ULP` exact math: EDF `Head-Last`/`Head-First` `lm_head` `AllGather` + active-quad `DualSurface` fold, shape-adaptive `Largest-First` (`< 384 MiB` or `CUDAGraph`) / `Attention-First` (`>= 384 MiB`), pre-`_MLP_POST` wait + split `bucket0_l0`/`bucket0_rest` SM90 `v4.b32` unpack, C++ `TensorImpl::_version` bump, and automatic `A6`/`A8`/`A10`/`A11` bridges |
| **Part C v3.1** | `sr36_zero1_adam.py` | `@sr-36` | `b8c483000411a12cbbd7f0c554430f9daaf2cb91fc4e49455f1c9133c51fcc47` | 8x ZeRO-1 sharded `embed.weight` + `non_2d` AdamW/Adam (**`-1.54 GiB`/GPU** at `1.2B`), dedicated `_adam_stream` overlapped 100% behind Stage-0 `PolarExpress`, SM90 2-group FP64 grad-norm + fused clipped `AdamW`, `64B` zero-copy `non_2d` `p.data` views (`0` `_foreach_copy_`/step), coalesced `pg_adam` RS/AG |
| **Unified Optimizer** | `optim_zero1.py` | Shared (`A9`) | `a7ba6d1c49280d7968b0c0762dc3811a3972d72f3df6c6ea29627626ae3134c2` | `ShardedInklingMuonH` unifying `Part A v4 + Part B v7.3 + Part C v3.1` across isolated `(WORLD, pg_ag, pg_adam, pg_ctrl)` process groups (`Stage-5b` post-`wait_all_rs` `_adam_stream` launch; pre-`sq_head` head-start variant also available at `sr-27/a9_phase2_prod/optim_zero1.py` `2790c558...`) + Stock-compatible `rank_state_dict()`, `load_rank_state_dict()`, and `export_folded_eval_state_dict()` |

---

## 2. Minimal `train.py` Integration (`4` Call Sites, `0` `model.py` Edits)

`ShardedInklingMuonH(...)` automatically installs `Part A`, `Part B`, and `Part C` hooks on `model` (and `opt.zero_grads()` / `GraphedTrunkEngine._patch_optimizer_zero_grads` automatically joins `Part C`'s `_ev_ag_ready` before `LEX.compose_vocab(model.embed.weight.detach(), ...)`). In `train.py`:

```python
# 1. Isolate scalar stats reduction onto opt.pg_ctrl (keeps WORLD clear for async RS/AG):
w_work = (
    dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, group=getattr(opt, "pg_ctrl", None), async_op=True)
    if world > 1 else None
)

# 2. Sample W_det for MTP AFTER model.hidden(...) so Part B's Head-Last _ev_head_ready is joined:
h = model.hidden(ids_1d, cu, mx)
if mtp_active and W_det is None:
    W_det = opt.head_act.detach()

# 3. Arm Part A + Part C backward RS hooks right before the final microbatch backward:
if is_last:
    opt.begin_backward_comm()
tot_m.backward()

# 4. Pass mtp_flat_buf as aux_ar_buf into opt.step(...) (runs on pg_ctrl concurrently with RS/Adam):
st = opt.step(
    lr_cur, adam_lr_cur, gW_src_for_gloo, head_works,
    mom_cd_frac=mom_cd_cur, batch_mult=batch_mult, fball_radius_scale=1.0,
    aux_ar_buf=(mtp_flat_buf if (mtp_active and world > 1) else None),
)
```

- **Clocked-step note**: If `nanotb.clock.stop()` (which calls `torch.cuda.synchronize()`) runs around every training step, set `opt._ag_engine.step_has_sync_barrier = True` after constructing `opt`; for unsynchronized back-to-back steps, leave the default `False` (`Head-Last` + `Attention-First` cross-step overlap).
- **Runtime A/B fallback**: `opt.set_a9_mode(rs_overlap=..., ag_overlap=..., zero1_adam=..., rs_bucket_balance=...)` or env vars `OTINK_A9_RS_OVERLAP`, `OTINK_A9_AG_OVERLAP`, `OTINK_A9_ZERO1_ADAM`, `OTINK_A9_RS_BUCKET_BALANCE` (`0`/`1`).
- **Clean shutdown**: Call `opt.close()` before `dist.destroy_process_group()`.

---

## 3. Verified Phase-2 Cross-Area Composability (`A1–A12`)

- **`A1` / `A2` / `A3` / `A4`**: Zero overlapping files or functions.
- **`A5` (`sr-28/a5-wave2@2fffce44b`)**: Composes cleanly with `G2_EPILOGUE` (`_MLP_POST_RES`, `_MLP_POST_RES_K`), `G8`, and `install_a10_g8_bridge()` across all `sac_*`, `mlp_only`, and `full_block_post_sac` layer wrappers (`max_dloss = 0.0` verified).
- **`A6` (`sr-39@5fe81a10b` + `sr-40` + `sr-41@af4f342b8`)**: `_refresh_a6_layer0_slice` updates real `dict` `model._a6_mlp_cache["dsts"][:3]` and `_PTR_TO_PACKED[pk0]` with bumped `TensorImpl::_version` counters right after Layer-0 `wait_b0_l0()`, and defers Layer `1..L-1` refresh to `_cb_blk1_entry`.
- **`A7` (`a7_merged_gen16` + `mtp_kernels.py` `v14`)**: `sr36_zero1_adam` binds permanent FP32 `model.embed.weight.grad = z1.emb_g_view`; `LEX.begin_step_embed_grad` + `LEX.finish_step_embed_grad()` accumulate directly into `emb_g_view` (`0 B` scratch) before `opt.step()` launches coalesced `pg_adam` RS (`max_dloss = 2.38e-7` verified).
- **`A8` (`sr-50/kernel-a8-unified@1102974c0`: `sr52_muon_ns` v4 + `sr26_optim_elem` v4)**: `PolarExpress` (`sr52_muon_ns`) runs on `main_stream` underneath `Part C` `_adam_stream` and `Part B` `pg_ag` `AllGather`s; `sr26_optim_elem` accelerates `lm_head` `AdamH + DualSurface` fold and `mtp_opt`, while `opt.adam_flat_buf = None` cleanly yields `embed`/`non_2d` to `Part C` `ZeRO1AdamController`.
- **`A10` (`sr-42@928e5d955`, `sr-43@a4aad96`, `sr-59@8d472cf8a`)**: `inkling_ckpt.dispatch_block` (`blk._sr27_ag_cb`) and `sr43_sac_ckpt` (`_fire_a9_pre_mlp_cb` / `_try_hook_sr43_sac`) fire Layer-0/Layer-1 `Part B` callbacks idempotently across `sac_full`, `sac_mm`, `sac_mm_ns`, `sac_mm_ckpt`, `sac_post`, `mlp_only`, and `full_block_post_sac`.
- **`A11` (`sr-62@cf65ecc4d` + `sr-63@4e77c6093` + `sr-64@cfdcee236`)**: `_try_hook_sr63_cuda_graphs()` + `sr63_cuda_graphs` automatically switch `Part B` to `Largest-First`, bind permanent `emb_g_view`/`_non2d_grad_views` into `GraphedTrunkEngine`, preserve `100% data_ptr()` invariance (`non_2d` zero-copy views + `torch._C._increment_version`), wait `wait_muon_ready()` before `fwd_graph.replay()`, and keep **`Head-Last` (`33.6..134.2 MB`) 100% overlapped across all CUDA-graphed trunk Super-Segments**; zero import-time `TRITON_CACHE_DIR`/`TMPDIR` overrides (`/dev/shm` safe).
- **`A12` (`sr-65` / `sr-68@d5abebbb2`)**: `_bump_param_versions` guards `not params[0].is_inference()` (`torch.inference_mode()` safe), `_wrapped_train(mode)` drains async comm only on `eval()` / `train(False)`, and `export_folded_eval_state_dict()` exports exact canonical Stock `model.pt` weights.
