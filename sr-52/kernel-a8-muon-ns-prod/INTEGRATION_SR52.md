# Area A8 Part B Standalone Drop-In (`sr52_muon_ns.py` v4, `@sr-52`)

- **Frozen Module**: `sr52_muon_ns.py` (`sha256 = c16b455e1020fedb06720eee976b9bb7f6b12639dbc898a2311c17e4e10b0e49`, `74,454 B`, `0 B` register spill across all 14 SM90a kernels).
- **8xH100 Verified (`Job 16`, `7f024d65...`)**:
  - `ok=True`, `dev_bpb_tool_args = 0.39246`, `roundtrip=True`, `causal=True`, `stateless=True` under `torch.inference_mode()`.
  - **`1.2B` (`(18, 2048, 5696, 16/4, 128; B=32, micro=1)`)**: **`-25.87 ms/step`** whole-step reduction (`+0.00 GiB` peak memory delta — `~68.84 GB <= 72.0 GiB` on live `w7880` `gd_a2 + sac_full` `#aad67c1 #36`).
  - 200-step `seed=0` parity: `step-1 |dLoss| <= 1e-4`, `max |dLoss| <= 0.14`, `final |dLoss| <= 0.01`.
- **Stripped Host `sac_full` Bidirectional Hot-Swap & Scorer Safety (`#8ed854e #32` & `#aad67c1 #33`)**:
  - `model.py` & `data_prep.py` have **0-byte diff** vs `/opt/start/mainline/v1_130m`; zero import-time `os.environ` mutations under `python3 -I`.
  - 4-rank Gloo stripped-`sac_full` bidirectional hot-swap (`Stock -> Part B -> Stock`, `SWA + SWA_late + PEMA` folded export + `importlib.util.spec_from_file_location` path-import + `torch.inference_mode()` `_M.logits`): **`dloss_steps2_4 = [0.0, 0.0, 0.0]`**, **`max_pema_dfold = 0.000e+00`**.
  - Deterministic static-shape `_pick_ns_impl` dispatch if `select_ns_impl(...)` is omitted; `SR52.set_sr52_enabled(OZ, False)` toggles back to stock; raises visibly on unsupported dtypes/shapes or `allow_tf32=True`.
