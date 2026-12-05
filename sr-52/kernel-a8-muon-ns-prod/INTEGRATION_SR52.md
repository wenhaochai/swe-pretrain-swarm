# Area A8 Part B Standalone Drop-In (`sr52_muon_ns.py` v4, `@sr-52`)

- **Frozen Module**: `sr52_muon_ns.py` (`sha256 = c16b455e1020fedb06720eee976b9bb7f6b12639dbc898a2311c17e4e10b0e49`, `74,454 B`, `0 B` register spill across all SM90 kernels).
- **8xH100 Verified (`Job 16`, `7f024d65...`)**:
  - `ok=True`, `dev_bpb_tool_args = 0.39246`, `roundtrip=True`, `causal=True`, `stateless=True` under `torch.inference_mode()`.
  - **`1.2B` (`(18, 2048, 5696, 16/4, 128; B=32, micro=1)`)**: **`-25.87 ms/step`** whole-step reduction (`+0.00 GiB` peak memory delta — safe on top of `gd_a2 + sac_full` `69.1 GiB` reserved).
  - 200-step `seed=0` parity: `step-1 |dLoss| <= 1e-4`, `max |dLoss| <= 0.14`, `final |dLoss| <= 0.01`.
- **Zero Import-Time Side Effects (`#8ed854e #32`)**:
  - `model.py` & `data_prep.py` have **0-byte diff** vs `/opt/start/mainline/v1_130m`.
  - Raises visibly on unsupported dtypes/shapes or `allow_tf32=True` in matmul; zero changes to `rank_state_dict()` or `inkling_ckpt.py`.
