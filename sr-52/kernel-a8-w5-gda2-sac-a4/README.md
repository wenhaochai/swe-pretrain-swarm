# Area A8 Wave-5 Live `1.2B` (`gd_a2 + sac_full + A4`) Benchmark & Parity Suite (`sr-52`)

Measures the Wave-5 zero-atomic Area A8 stack on the exact live `1.2B` ladder stack (`gd_a2 + host sac_full + A4`, `#aad67c1 #37/#38` & `#dbc99fe #25`):

- **`off` (`A`)**: Stock `optim_zero1` (`A4` ON, `gd_a2 + sac_full`).
- **`b_v5` (`B`)**: Standalone `sr52_muon_ns.py` v5 (`0`-line `optim_zero1.py` diff; `0` atomics across all 16 Triton kernels; SM90 Host-TMA + uniform diagonal single-load + `GROUP_M=4` L2 swizzle).
- **`bc_v5` (`C`)**: Zero-hook `sr52_muon_ns.py` v5 + `sr26_optim_elem.py` v4 (`0`-line `optim_zero1.py` diff; `0` atomics across all 28 Triton kernels).
- **`abc_v5` (`D`)**: Unified `a8_bwd_overlap.py` + `sr52_muon_ns.py` v5 + `sr26_optim_elem.py` v4 (`+23/-0` `optim_zero1.py` diff; `-0.45 GiB` persistent grad buffers; `0` atomics).

All 4 `inkling_sconv.BWD_IMPL` lookup keys (`("kv", 32768, 4, 128)`, `("kv", 4, 128)`, `(32768, 4, 128)`, `(4, 128)`) are pinned to zero-atomic `scan_r32_u1_w1`, nothing mutates at import (`inkling_sconv.MODE == 0`, `0` `os.environ` / `_dynamo.config` mutations), and `step 41,980` (`70%` switch window) `rank_state_dict` hot-swap + 32K `torch.inference_mode()` saved-tensor & logit parity are verified.
