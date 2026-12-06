# Area A8 (`#ef2e3eb`) — Surgical Host Integration Guide (`Unified A8 v5`: `Part A + Part B v5 + Part C v4`)

## 1. Drop-In Files & Ownership (`Rule 13`, `origin/sr-52/kernel-a8-muon-w5:sr-52/kernel-a8-abc-w5-prod/`)

| Component | File | Owner (`Rule 13`) | `SHA-256` | What It Accelerates & Guarantees |
|---|---|---|---|---|
| **Part A** | `a8_bwd_overlap.py` | `@sr-50` (lead) | `3275bee2574bbc7c04a927b29b85bc81b4f10c17fb619f4b061bb8df1f83bcb1` | Multi-PG (`head_pg`, `muon_rs_pg`, `adam_pg`) & multi-stream (`head_stream`, `pack_stream`, `adam_stream`, `ag_stream`) backward-to-optimizer overlap: overlaps `lm_head` `RowEq-AdamH` + `AllGather` + `DualSurface` fold and `mtp_mod` `AllReduce` + clip + `AdamW` behind final-microbatch `tot_m.backward()`, reverse-layer `post_accumulate_grad_hook` packing + immediate `p.grad` HBM release (`-0.45 GiB` persistent on `1.2B`) + rank-banded `Reduce(AVG)`, joined `embed + non_2d` `adam_stream`, and pipelined largest-first `PolarExpress` + `ag_stream` `AllGather`. |
| **Part B v5** | `sr52_muon_ns.py` | `@sr-52` | `a21caa5d98ba5c60ec0cad5735921f9dbff7dc4355ed1cb41b7d80864af2e238` | **100% Zero-Atomic (`0` `tl.atomic_*`, `0` `atom.global`/`red.global` in PTX)** across all `16` `@triton.jit` functions (`23/23` SM90a specializations: `0 B` spill, `0 B` global scratch): SM90 Host-TMA (`cp.async.bulk.tensor.2d` with `(M % BM) == 0` cross-batch guard), `GROUP_M=4` 2D block-triangular L2 swizzle + uniform diagonal single-load in `_syrk_xxt` & `_syrk_q_ss`, 2-stage deterministic FP64 partial-array reductions, persistent `M <= 16` NorMuonH kernel, pinned deterministic `_pick_ns_impl`, and strict non-swallowing `select_ns_impl`. |
| **Part C v4** | `sr26_optim_elem.py` | `@sr-26` | `5786d97d0b24da6fc0ce1d5340bc5bf645b3202da8f5eaa0d605b902ede49126` | **100% Zero-Atomic** SM90a-PTX-verified `IS_VEC: tl.constexpr` flat-slab FP32 `Adam`/`AdamW` (`0 B` spill), `40`-reg `v4.b32` `64x64` `pack_grads` & `53`-reg `unpack_params` (`(d_out % 8 == 0) & (d_in % 8 == 0)` guard), `20`-reg `multi_sq_sum`, 1-row/CTA IEEE-754 FP64 `RowEq-AdamH`, `fold_surface_rows_inplace_`, and C++ `TensorImpl::_version` + `_ws_dirty` invalidation. |

- **100% Zero Global Atomics Across the Entire 3-Part Area A8 Stack (`#aad67c1 #38`, `#dbc99fe #25`)**: `grep -rn "atomic_" a8_bwd_overlap.py sr52_muon_ns.py sr26_optim_elem.py` returns **`0` matches** (`28` `@triton.jit` kernels total across Part B v5 + Part C v4, every reduction is deterministic 2-stage).
- **Nothing Changes at Import (`#dbc99fe #25` Note 2, `#aad67c1 #37` Item 4)**: `0` edits to `model.py`, `data_prep.py`, `inkling_ckpt.py`, `inkling_attn_fused.py`, or `Area A4` sconv modules; `0` `os.environ`, `torch._dynamo.config`, or `torch._inductor.config` mutations anywhere in `a8_bwd_overlap.py`, `sr52_muon_ns.py`, `sr26_optim_elem.py`, `optim_zero1.py`, or `train.py`.

## 2. Two Surgical Port Options for `step 41,980` (`70%` Switch Window)

### Option A: Zero-Hook `Part B v5 + Part C v4` (`0` lines touched in `optim_zero1.py` or `model.py`)
```python
import sr52_muon_ns as SR52_NS
import sr26_optim_elem as SR26

SR52_NS.install_into_optim_zero1(OZ, enabled=True)
SR26.install_into_optim_zero1(OZ)
```

### Option B: Full `Unified A8 v5` (`Part A + Part B v5 + Part C v4`, `-0.45 GiB` persistent HBM on `1.2B`)
1. `optim_zero1.py`: `+23 / -0` lines (`prod/optim_zero1.py`: instantiate `self._a8_overlap = A8O.A8BackwardOverlapEngine(self, model)` and delegate `begin_backward_overlap` / `step`).
2. `train.py`: call `SR52_NS.install_into_optim_zero1(OZ, enabled=True)`, `SR26.install_into_optim_zero1(OZ)`, `SR26.install_into_a8_overlap(A8O)`, bind `mtp_mod` (`opt._a8_overlap.bind_mtp_module(...)`), and call `opt.begin_backward_overlap(...)` right before final-microbatch (`if is_last:`) `tot_m.backward()`.
