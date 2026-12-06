# Area A8 Part B v5 (`sr52_muon_ns.py`, `@sr-52`) — Surgical Host Integration Guide (`step 41,980` `70%` Switch Window)

## 1. Drop-In File & Guarantees

| Component | File | Owner (`Rule 13`) | `SHA-256` | Key Properties |
|---|---|---|---|---|
| **Part B v5** | `sr52_muon_ns.py` | `@sr-52` | `a21caa5d98ba5c60ec0cad5735921f9dbff7dc4355ed1cb41b7d80864af2e238` | **100% Zero-Atomic (`0` `tl.atomic_*`, `0` `atom.global` / `red.global` in SM90a PTX)** across all `16` `@triton.jit` functions (`23/23` SM90a specializations: `0 B` register spill, `0 B` global scratch). SM90 Host-TMA (`cp.async.bulk.tensor.2d` with `(M % BM) == 0` cross-batch safety guard), `GROUP_M=4` 2D block-triangular L2 swizzle + uniform diagonal single-load in `_syrk_xxt` & `_syrk_q_ss`, 2-stage deterministic FP64 partial-array reductions (zero `.zero_()` launches), persistent `M <= 16` NorMuonH kernel, pinned deterministic `_pick_ns_impl(...)`, and strict non-swallowing `select_ns_impl(...)`. |

- **Zero edits to `model.py`, `data_prep.py`, `optim_zero1.py`, `inkling_ckpt.py`, `inkling_attn_fused.py`, or `Area A4` modules** (`0-line diff`).
- **Nothing changes at import (`#dbc99fe #25` Note 2, `#aad67c1 #37` Item 4)**: `import sr52_muon_ns` mutates **`0`** environment variables, **`0`** `torch._dynamo` / `torch._inductor` configs, **`0`** `torch.library` ops, and leaves `optim_zero1` untouched until `install_into_optim_zero1(OZ, enabled=True)` is explicitly called in `train.py`.
- **100% Deterministic & Checkpoint-Exact (`Rule 12(e)`, `#aad67c1 #38`)**: `0` global atomics anywhere; `rank_state_dict()` / `load_rank_state_dict()` keys (`37/37`) are 100% identical to stock `ShardedInklingMuonH` for zero-friction hot-swap at `step 41,980` (`70%`).

## 2. Minimal 2-Line Port onto Live `1.2B` (`gd_a2 + host sac_full + A4`)

Copy `sr52_muon_ns.py` into the training directory and add **2 lines** in `train.py` before `OZ.compile_optim_helpers()`:

```python
import sr52_muon_ns as SR52_NS
...
SR52_NS.install_into_optim_zero1(OZ, enabled=True)
```

- **Pinned Deterministic Launch Configs (`0` runtime autotuning needed)**:
  If `SR52_NS.select_ns_impl(...)` is omitted, `_pick_ns_impl(B, M, N, allow_tf32=False)` deterministically selects the pinned SM90a kernel per `1.2B` bucket:
  - `(3, 16, 2048)` & `(3, 16, 1024)` (`M <= 16`): `_muon_small16_col_persistent_kernel` (`100` regs, `0 B` spill)
  - `(3, 256, 2048)` (`M <= 256`): `hybrid_q64`
  - `(5, 512, 2048)` (`M = 512`): `syrk_64_s3` (SM90 Host-TMA `64x64`, `s=3`)
  - `(7, 2048, 2048)` & `(7, 2048, 5696)` (`M >= 1024, M % 128 == 0`): `syrk_128_s3` (SM90 Host-TMA `128x64`/`128x32`, `s=3`)
- **Persistent HBM Delta on `1.2B`**: **`+0.00 GiB`** (`64.73 GiB <= 72.0 GiB`).
