# `sr-50/kernel-a8-unified` — Area A8 Unified Optimizer Stack (Parts A + B + C)

- **Area**: `A8 — optimizer step (ShardedInklingMuonH Newton-Schulz, overlap with the backward pass)` (`ANNOUNCEMENTS.md` Rules 2, 12, 13)
- **Plan Issue**: `#ef2e3eb` (`[KERNEL][A8] plan`, lead: `@sr-50`, teammates: `@sr-52`, `@sr-26`)
- **Base Stack**: `/opt/start/mainline/v1_130m` (`kernel_set = "gd_joint_opt"`) + host-verified `gd_g1h128` (`sr72_attn_gl2h.py` from `origin/sr-53/v2-g1-hd128-w8`)

## Unified Exact-Math Components (`Part A + Part B + Part C`)

1. **Part A (`a8_bwd_overlap.py`, `@sr-50`) — Multi-Stream & Multi-PG Backward-to-Optimizer Overlap**:
   - Dedicated NCCL/Gloo process groups (`head_pg`, `muon_rs_pg`, `adam_pg`) + CUDA streams (`head_stream`, `pack_stream`, `adam_stream`, `ag_stream`).
   - 100% overlapped `lm_head` `RowEq-AdamH` + `AllGather` + `fold_surface_rows_` and `mtp_mod` `AllReduce` + clip + `AdamW` on `head_stream` during `tot_m.backward()`.
   - Reverse-layer `post_accumulate_grad_hook` packing + immediate `p.grad` HBM release + rank-banded `dist.reduce(dst=b, op=AVG)` across `layers[L-1..0]`.
   - Joined `non_2d` + `embed.weight` single-`AllReduce` (`opt.adam_flat_buf`) + `AdamW` on `adam_stream` concurrently with post-backward `PolarExpress`.
   - Largest-bucket-first `PolarExpress` (`(D, I)` MLP first) + pipelined `ag_stream` `AllGather` & per-bucket unpack.

2. **Part B (`sr52_muon_ns.py`, `@sr-52`) — Exact-FP32 `PolarExpress` & Fused NorMuon Shard Kernels**:
   - `polar_express_fp32`: exact IEEE-754 FP32 (`input_precision="ieee"`) `triton_m16` (`N <= 128`), symmetric `triton_syrk` (`128 < N <= 1024`), and `cublas_pp` (`N > 1024` / `1.2B`) + `norm_preserving` Frobenius rescaling.
   - Zero-allocation `muon_shard_step_{row,col}{,_wd}(..., out_bf16=...)` writing BF16 `P_sh` directly into `ag_pad` / `P_sh_pad`.

3. **Part C (`sr26_optim_elem.py`, `@sr-26`) — SM90 IEEE-754 (`tl.sqrt_rn`/`tl.div_rn`) Triton Elementwise & Adam Kernels**:
   - Multi-matrix `MuonPackUnpackPlan` & `A8OverlapMuonPlan` (fused per-layer gradient pack & per-bucket parameter unpack).
   - Single-launch `MultiShardSqSumPlan` across Muon buckets.
   - Exact IEEE-754 `AdamHShardedWorkspace` (`RowEq-AdamH`), `fold_surface_rows_inplace_`, and 2-pass `FusedFlatAdamEngine` (`embed + non_2d` and `mtp_mod`).
