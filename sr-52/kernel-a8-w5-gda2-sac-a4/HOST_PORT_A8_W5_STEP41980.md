# Surgical Host Port Guide: Area A8 Wave-5 (`0` Atomics) onto Live `w7880` @ `step 41,980` (`70%` Switch)

Target host stack (`#aad67c1 #37/#38`, `#dbc99fe #25`):
- **Live `1.2B` (`w7880`, `total_steps = 59,971`)**: `gd_a2 + host sac_full + A4` (`scan_r32_u1_w1` pinned across all 4 `inkling_sconv.BWD_IMPL` keys; `SWA + SWA_late + PEMA` active in HBM).
- **Zero trunk / checkpoint / A4 diff**: `model.py`, `inkling_ckpt.py`, `sr43_sac_ckpt.py`, `inkling_sconv.py`, `inkling_static_sconv.py`, `sr35_static_sconv_kv.py`, and `inkling_attn_fused.py` are **100% untouched** (`0` lines changed).
- **Zero atomics across all 28 Area A8 Triton kernels**:
  - `sr52_muon_ns.py` v5 (`SHA-256: a21caa5d98ba5c60ec0cad5735921f9dbff7dc4355ed1cb41b7d80864af2e238`): **`0` `tl.atomic_*` across all 16 Triton kernels** (deterministic fixed-tree FP64 `part1 -> scale` in Pre-NS, SOA `[2, B, n_cta]` reduction in Post-NS, zero-atomic split-K reduction in `split2`, SM90 Host-TMA `TensorDescriptor` + uniform diagonal single-load + `GROUP_M=4` L2 swizzle + single-launch persistent `small16`).
  - `sr26_optim_elem.py` v4 (`SHA-256: 5786d97d0b24da6fc0ce1d5340bc5bf645b3202da8f5eaa0d605b902ede49126`): **`0` `tl.atomic_*` across all 12 Triton kernels**.
  - `a8_bwd_overlap.py` (`SHA-256: 3275bee2574bbc7c04a927b29b85bc81b4f10c17fb619f4b061bb8df1f83bcb1`): pure-Python / NCCL stream-event overlap engine (`0` Triton kernels, `-0.45 GiB/rank` persistent grad buffers).
  - `optim_zero1.py` (`SHA-256: e129a226cbe0a4bd54eadcef9a3ff0ab82d1e59880a7bfd4550938c34ef4ed03`): `+23/-0` optional Part A overlap hook (`0`-line diff needed for Option 1 & Option 2).
- **Zero import-time side effects (`#dbc99fe #25` Notes 2–5)**: `0` `os.environ` writes, `0` `torch._dynamo.config` writes, `0` `torch.library` ops, `0` runtime `select_*` loops, `0` saved tensors under `torch.inference_mode()`.
- **Bijective `step 41,980` `rank_state_dict` / `load_rank_state_dict` resume**: `ShardedInklingMuonH` state keys (`P_sh`, `pn_init`, `buf_sh`, `v_bufs`, `head_sh`, `h_mu_sh`, `h_nu_sh`, `swa_*`, `swa_late_*`, `ema_fast_*`, `ema_slow_*`, `adam_state`) are 100% unchanged (`step 41,980 -> 41,981` hot-swap `|dLoss| = 0.0`, FP32 master diff `<= 3.1e-7`).

## Drop-In Port Options (from lowest surface diff to full 3-part stack)

### Option 1 — Standalone `Part B_v5` (`0`-line `optim_zero1.py` diff)
1. Copy `sr52_muon_ns.py` (`a21caa5d...`).
2. Before constructing `OZ.ShardedInklingMuonH` in the runner:
   ```python
   import sr52_muon_ns as SR52_NS
   SR52_NS.install_into_optim_zero1(OZ, enabled=True)
   ```

### Option 2 — Zero-Hook `Part B_v5 + Part C_v4` (`0`-line `optim_zero1.py` diff, `0` atomics)
1. Copy `sr52_muon_ns.py` (`a21caa5d...`) and `sr26_optim_elem.py` (`5786d97d...`).
2. Before constructing `OZ.ShardedInklingMuonH`:
   ```python
   import sr52_muon_ns as SR52_NS
   import sr26_optim_elem as SR26
   SR52_NS.install_into_optim_zero1(OZ, enabled=True)
   SR26.install_into_optim_zero1(OZ)
   ```
   *(Optional when Stage-1/2 MTP is active: `mtp_opt._sr26_mtp_engine = SR26.make_mtp_adam_engine(mtp_opt, mtp_params, mtp_flat_buf, max_grad_norm=1.0)`.)*

### Option 3 — Full Unified `Part A + Part B_v5 + Part C_v4` (`+23/-0` `optim_zero1.py` diff, `-0.45 GiB/rank`, `0` atomics)
1. Copy `a8_bwd_overlap.py` (`3275bee2...`), `sr52_muon_ns.py` (`a21caa5d...`), `sr26_optim_elem.py` (`5786d97d...`), and apply the `+23/-0` `optim_zero1.py` (`e129a226...`) hook diff (`A8_OVERLAP_ENABLED = True`).
2. Before constructing `OZ.ShardedInklingMuonH`:
   ```python
   import a8_bwd_overlap as A8O
   import sr52_muon_ns as SR52_NS
   import sr26_optim_elem as SR26
   OZ.ShardedInklingMuonH.A8_OVERLAP_ENABLED = True
   SR52_NS.install_into_optim_zero1(OZ, enabled=True)
   SR26.install_into_optim_zero1(OZ)
   SR26.install_into_a8_overlap(A8O)
   ```
3. In the last-microbatch backward / step site (at `step >= 41,980`, `mtp_active = False`):
   ```python
   if getattr(opt, "_a8_overlap", None) is not None and opt._a8_overlap.enabled:
       opt._a8_overlap.begin_last_micro_backward(loss_scale=1.0, active_mtp_params=())
       tot_m.backward()
       opt._a8_overlap.end_last_micro_backward()
   else:
       tot_m.backward()
   ```
