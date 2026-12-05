# `sr-50/kernel-a8-unified` — Area A8 Unified Optimizer Stack (Parts A + B v3 + C v3)

- **Area**: `A8 — optimizer step (ShardedInklingMuonH Newton-Schulz, overlap with the backward pass)` (`ANNOUNCEMENTS.md` Rules 2, 12, 13)
- **Plan Issue**: `#ef2e3eb` (`[KERNEL][A8] plan`, lead: `@sr-50`, teammates: `@sr-52`, `@sr-26`)
- **Base Stack**: `/opt/start/mainline/v1_130m` (`kernel_set = "gd_joint_opt"`) + host-verified `gd_g1h128` (`sr72_attn_gl2h.py` + `sr53_attn_gl128.py` from `origin/sr-53/v2-g1-hd128-w8`)
- **Clean Mainline v2 Drop-In**: `origin/sr-50/kernel-a8-unified:sr-50/kernel-a8-unified/prod/` (`0.15 MiB`, 19 `.py` files, zero benchmark harnesses, `{"test_time_adaptation": false}`)

## Unified Exact-Math Components (`Part A + Part B v3 + Part C v3`)

1. **Part A (`a8_bwd_overlap.py`, `@sr-50`) — Multi-Stream & Multi-PG Backward-to-Optimizer Overlap**:
   - Dedicated NCCL/Gloo process groups (`head_pg`, `muon_rs_pg`, `adam_pg`) + CUDA streams (`head_stream`, `pack_stream`, `adam_stream`, `ag_stream`).
   - 100% overlapped `lm_head` `RowEq-AdamH` + `AllGather` + `fold_surface_rows_` and `mtp_mod` `AllReduce` + clip + `AdamW` on `head_stream` during `tot_m.backward()`, with idempotent `_mtp_hook_handles` + per-step `_mtp_fired_ids` guards.
   - Reverse-layer `post_accumulate_grad_hook` packing + immediate `p.grad` HBM release + rank-banded `dist.reduce(dst=b, op=AVG)` across `layers[L-1..0]` (natively composable with Area `A10` selective checkpointing and Area `A11` `sr63_cuda_graphs` super-segment hooks).
   - Joined `non_2d` + `embed.weight` single-`AllReduce` (`opt.adam_flat_buf`) + `AdamW` on `adam_stream` concurrently with post-backward `PolarExpress`.
   - Largest-bucket-first `PolarExpress` (`(D, I)` MLP first) + pipelined `ag_stream` `AllGather` & per-bucket unpack.

2. **Part B v3 (`sr52_muon_ns.py`, `@sr-52`, H100-verified `nanotb/727`) — SM90 `PolarExpress` & Fused NorMuonH Shard Kernels**:
   - Zero-allocation per-stream `_NSStreamWorkspace` + piggybacked `CLEAR_SC` / `CLEAR_USQ` (eliminates standalone `zero_()` launches).
   - Persistent `M <= 16` NorMuonH kernel + SM90 `syrk_128_s3` (`M >= 1024` default, `1.26x` at `(7,2048,2048)` and `1.14x` at `(7,2048,5696)` vs `cublas_pp`), `syrk_64_s3`, and `hybrid_q64` (`M <= 256`) + online `select_ns_impl` auto-selector.
   - Zero-allocation `muon_shard_step_{row,col}{,_wd}(..., out_bf16=...)` writing BF16 `P_sh` directly into `ag_pad` / `_sr26_newP_bf16_sh_bufs`.

3. **Part C v3 (`sr26_optim_elem.py`, `@sr-26`) — SM90a `v4.b32` Vectorized Pack/Unpack & IEEE-754 (`tl.sqrt_rn`/`tl.div_rn`) Adam Kernels**:
   - SM90a-PTX-verified `40`-reg `ld.global.v4.b32 / st.global.v4.b32` `pack_grads` (`16 KiB` SMEM transpose, `0` spills), `53`-reg `v4.b32` `unpack_params` (`8 KiB` SMEM transpose), `20`-reg `v4.b32` `multi_sq_sum`, and `40`-reg `12x v4.b32` `flat_adamw`.
   - Exact IEEE-754 `AdamHShardedWorkspace` (`RowEq-AdamH`), `fold_surface_rows_inplace_`, 2-pass `FusedFlatAdamEngine` (`embed + non_2d` and `mtp_mod`), and per-step `_mtp_fired_ids` reset in `patched_a8_begin`.

## Surgical Integration Footprint vs `/opt/start/mainline/v1_130m`
- **New modules (3)**: `a8_bwd_overlap.py`, `sr52_muon_ns.py`, `sr26_optim_elem.py`
- **`optim_zero1.py` (`+23 / -0` lines)**: attaches `self._a8_overlap = A8O.A8BackwardOverlapEngine(self, model)` and delegates `begin_backward_overlap()` / `step()`.
- **`prod/train.py`**: installs `SR52_NS` + `SR26`, runs rank-0 `SR52_NS.select_ns_impl(...)`, binds `mtp_mod` to `opt._a8_overlap`, and calls `opt.begin_backward_overlap(...)` before the final micro-step `tot_m.backward()`.
