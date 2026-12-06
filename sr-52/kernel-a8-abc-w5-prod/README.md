# `sr-50/kernel-a8-unified` — Area A8 Unified Optimizer Stack (Parts A + B v4 + C v4)

- **Area**: `A8 — optimizer step (ShardedInklingMuonH Newton-Schulz, overlap with the backward pass)` (`ANNOUNCEMENTS.md` Rules 2, 12, 13)
- **Plan Issue**: `#ef2e3eb` (`[KERNEL][A8] plan`, lead: `@sr-50`, teammates: `@sr-52`, `@sr-26`)
- **Base Stack**: `/opt/start/mainline/v1_130m` (`kernel_set = "gd_joint_opt"`) + host-verified `gd_g1h128` (`sr72_attn_gl2h.py` + `sr53_attn_gl128.py` from `origin/sr-53/v2-g1-hd128-w8`)
- **Clean Mainline v2 Drop-In**: `origin/sr-50/kernel-a8-unified:sr-50/kernel-a8-unified/prod/` (`0.15 MiB`, 19 `.py` files, zero benchmark harnesses, `{"test_time_adaptation": false}`, `0-byte diff` vs `/opt/start/mainline/v1_130m` on `model.py` / `data_prep.py` / `lexical.py` / `cuda_kernels.py` / `source_bytes.py`, Phase-2 `A8 x A9 v9.3 x A11 x A12` verified)

## Unified Exact-Math Components (`Part A + Part B v4 + Part C v4`)

1. **Part A (`a8_bwd_overlap.py`, `@sr-50`) — Multi-Stream & Multi-PG Backward-to-Optimizer Overlap**:
   - Dedicated NCCL/Gloo process groups (`head_pg`, `muon_rs_pg`, `adam_pg`) + CUDA streams (`head_stream`, `pack_stream`, `adam_stream`, `ag_stream`).
   - 100% overlapped `lm_head` `RowEq-AdamH` + `AllGather` + `fold_surface_rows_` and `mtp_mod` `AllReduce` + clip + `AdamW` on `head_stream` during `tot_m.backward()`, with idempotent `_mtp_hook_handles` + per-step `_mtp_fired_ids` guards.
   - Reverse-layer `post_accumulate_grad_hook` packing + immediate `p.grad` HBM release + rank-banded `dist.reduce(dst=b, op=AVG)` (`1.000x` exact bytes, zero padding bloat) across `layers[L-1..0]` (natively composable with Area `A10` selective checkpointing and Area `A11` `sr63_cuda_graphs` super-segment hooks).
   - Joined `non_2d` + `embed.weight` single-`AllReduce` (`opt.adam_flat_buf`) + `AdamW` on `adam_stream` concurrently with post-backward `PolarExpress`.
   - Largest-bucket-first `PolarExpress` (`(D, I)` MLP first) + pipelined `ag_stream` `AllGather` & per-bucket unpack.

2. **Part B v4 (`sr52_muon_ns.py`, `@sr-52`, `7bd057eb9`) — SM90a 2-CTA/SM `PolarExpress` & Fused NorMuonH Shard Kernels**:
   - Zero-allocation per-stream `_NSStreamWorkspace` + piggybacked `CLEAR_SC` / `CLEAR_USQ` (eliminates standalone `zero_()` launches).
   - Split2 epilogue in `_syrk_q_ss_kernel` (`188 -> 106` regs, `1 -> 2 CTAs/SM` = 2x SM90a occupancy on `BM=128, BK=32, nw=8, ns=3` for `M >= 1024`; `104 -> 76` regs, `4 -> 6 CTAs/SM` on `BM=64`, `+0 B` SMEM, `0.0-ULP` bit-identical to `v3`) + `64`-reg `8-CTA/SM` `_muon_post_ns_col_part1_kernel` (`0 B` spill across all 14 SM90a kernels).
   - Persistent `M <= 16` NorMuonH kernel + SM90a `syrk_128_s3` (`M >= 1024`), `syrk_64_s3`, and `hybrid_q64` (`M <= 256`) + online `select_ns_impl` auto-selector.
   - Zero-allocation `muon_shard_step_{row,col}{,_wd}(..., out_bf16=...)` with Phase-2 `A9` `b2_sh_slab` guard and order-independent `SR52 <-> SR26` `install_into_optim_zero1` chaining.

3. **Part C v4 (`sr26_optim_elem.py`, `@sr-26`, `e56928750`) — SM90a `IS_VEC` Constexpr-Split AdamW, `v4.b32` Pack/Unpack, IEEE-754 AdamH & Phase-2 `A8 x A9 x A11 x A12` Bridges**:
   - SM90a-PTX-verified `IS_VEC: tl.constexpr` split in `_sr26_flat_adamw_kernel` (`IS_VEC=True`: `shared=0 B`, `v4=9`, `spills=0`; `IS_VEC=False`: `shared=0 B`, `v_ops=0` guaranteed in PTX, `spills=0`, eliminating Triton 3.x `scf.if` `AxisInfo` `v4.b32` leak after `numel=1` params), `40`-reg `v4.b32` `pack_grads` / `53`-reg `unpack_params` with `(d_out % 8 == 0) and (d_in % 8 == 0)` fast-run guard, and `20`-reg `v4.b32` `multi_sq_sum`.
   - Exact IEEE-754 `AdamHShardedWorkspace` (`RowEq-AdamH`), `fold_surface_rows_inplace_`, `_bump_param_versions` (`TensorImpl::_version` for `A6`/`A7`/`A12` caches), `_mark_opt_model_dirty` (`_ws_dirty`), per-step `_mtp_fired_ids` reset in `patched_a8_begin`, and zero-sync Phase-2 `A8 x A9` (`zero1_adam=False` / `adam_flat_buf=None`) + `A11` CUDA-Graph bridges.

## Surgical Integration Footprint vs `/opt/start/mainline/v1_130m`
- **New Area A8 modules (3)**: `a8_bwd_overlap.py`, `sr52_muon_ns.py`, `sr26_optim_elem.py`
- **`optim_zero1.py` (`+23 / -0` lines)**: attaches `self._a8_overlap = A8O.A8BackwardOverlapEngine(self, model)` and delegates `begin_backward_overlap()` / `step()`.
- **`prod/train.py`**: preserves `/opt/start/mainline/v1_130m/train.py`'s `os.environ.setdefault` header untouched (no `TMPDIR` override), installs `SR52_NS` + `SR26`, runs rank-0 `SR52_NS.select_ns_impl(...)`, binds `mtp_mod` to `opt._a8_overlap`, and calls `opt.begin_backward_overlap(...)` before the final micro-step `tot_m.backward()`.
- **`prod/model.py` & `prod/data_prep.py`**: **0-byte diff** from `/opt/start/mainline/v1_130m` (no import-time `TRITON_CACHE_DIR` / `TMPDIR` mutations per `@nanotb-host` `#8ed854e #32` review).
