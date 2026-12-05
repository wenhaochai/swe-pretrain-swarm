# `sr-50/kernel-a8-bwd-overlap` — Area A8 Part A: Exact-Math Backward-to-Optimizer Multi-Stream Overlap

- **Area**: `A8 — optimizer step (ShardedInklingMuonH Newton-Schulz, overlap with the backward pass)` (`ANNOUNCEMENTS.md` Rules 2, 12, 13)
- **Plan Issue**: `#ef2e3eb` (`[KERNEL][A8] plan`, lead: `@sr-50`, teammates: `@sr-52`, `@sr-26`)
- **Base Stack**: `/opt/start/mainline/v1_130m` (`kernel_set = "gd_joint_opt"`) + host-verified `gd_g1h128` (`inkling_attn_fused.py`, `sr72_attn_gl.py`, `sr72_attn_gl2.py`, `sr53_attn_gl128.py` from `origin/sr-53/v2-g1-hd128-w8`)

## Summary of Exact-Math Speedup (`a8_bwd_overlap.py`)

Eliminates serialization between `tot_m.backward()` and `ShardedInklingMuonH.step()` + `mtp_opt.step()` across all 4 ladder shapes (`130M`, `300M`, `520M`, `1.2B`) with **zero** mathematical approximation (exact IEEE-754 FP32 state/reductions, unchanged checkpoint & `rank_state_dict()` resume, `torch.inference_mode()` safe):

1. **Multi-ProcessGroup & Multi-Stream Isolation (`head_pg`, `muon_rs_pg`, `adam_pg`)**: removes the default-PG FIFO head-of-line stall (`sq_head` blocking behind gigabytes of trunk collectives).
2. **100% Overlapped `lm_head` `RowEq-AdamH` + `head_act_pad` `AllGather` + `fold_surface_rows_`**: executes on `head_stream` concurrently with `tot_m.backward()`.
3. **100% Overlapped `mtp_mod` `AllReduce` + Clip + `mtp_opt.step()`**: executes on `head_stream` as soon as `mtp_mod` finishes at the top of `tot_m.backward()` (deadlock-safe even when `idx2/idx3` is empty on a subset of ranks).
4. **Reverse-Layer `post_accumulate_grad_hook` Packing + Immediate `p.grad` Release + Rank-Banded `dist.reduce(dst=b, op=AVG)`**: packs 2D `muon_params` per layer onto `pack_stream`, frees `p.grad` HBM immediately via `record_stream`, and streams rank bands `b = world-1..0` as layers `L-1..0` complete (`7/8` of Muon gradient reductions hidden behind `layers[L-2..1]` backward; band `0` + 1-launch `sq_muon` AR overlapped with `SmearGate` + `embed.weight` backward).
5. **Split `non_2d` & `embed.weight` `AllReduce` + Overlapped `adam.step()`**: launches `non_2d` AR at `embed_norm`, then `embed.weight` AR + 2-slice clip + fused `adam.step()` on `adam_stream` concurrently with post-backward `PolarExpress`.
6. **Largest-Bucket-First `PolarExpress` + Pipelined `ag_stream` `AllGather` & Per-Bucket Unpack**: computes `(D, I)` MLP (`~72%` of Muon bytes) first and overlaps its `AllGather` + parameter unpack with smaller buckets' `PolarExpress`.
