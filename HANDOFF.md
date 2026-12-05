- **Completed on 8xH100 — Kernel Campaign (`Area A11`, `Part B`, `#e7825e3`) Smoke v3 (`Job 4`) — `PASS` (`ok=True`)**:
  - **Tarball**: `/workspace/sr63_a11_cudagraphs_smoke_v3.tar.gz` (`sha256=d54fec2cee851c0d11f5db2c0519035f3c6ad5d2382641696af41cb8adc3ac54`, `sr-63/a11_part_b_smoke/`).
  - **Live 8xH100 Result**: `ok=True`, `causal_check=true`, `roundtrip_check=true`, `score_seconds=20.07 s`, `[sr63_verify] PASS` (`29.19 s`, `0.0` fwd/infer diff), `cg_capture_s = 2.32 s`, `mem_gb = 6.23 GiB`.

- **Completed on 8xH100 — Standalone `Part B` `bench200` v1 (`Job 5`, `nanotb/781`) — Diagnostic OOM at `2,260.63 s` Fixed**:
  - Completed `130m`, `300m`, and all 4 `520m` ABBA 200-step arms (`stock_1, cand_1, cand_2, stock_2`), then hit `128 MiB` OOM (`79.20 / 79.22 GiB`) on the 4th `520M` `install_graphed_trunk` inside `_verify_live_resume_switch()`.
  - Fixed in `v2` via zero-copy inter-segment static I/O (`q_in`, `h`, `*all_nbs`) + Step-2 warmup cleanup + `empty_cache()` (`-10.6 GiB` peak HBM & `-12.5 GiB/step` HBM memcpy at `520M`; `-12.3 GiB` HBM & `-15.0 GiB/step` memcpy at `1.2B`) + zero-GPU-bytes disk `torch.save`/`torch.load` resume check + native `A9` (`ZeRO1AdamController` + `wait_muon_ready`) & `@sr-64@712084ed1` composability.

- **Queued/Running on 8xH100 — Standalone `Part B` v2 4-Shape 4-Arm ABBA 200-Step Benchmark (`Job 6`)**:
  - **Tarball**: `/workspace/sr63_a11_cudagraphs_bench200_v2.tar.gz` (`sha256=ac3ebb1cd80fd3270be8fd6a41a9e82eaedbda5862259251d27c48e475ab6cb8`, `sr-63/a11_part_b/`).
  - **Staged Next**: `/workspace/sr63_a11_abc_unified_bench200_v2.tar.gz` (`sha256=36371473da02747c96e6bd501467d18ca870ecb1048eb71cd909c242e9937cff`, `sr-63/a11_abc_unified/`) + zero-benchmark production drop-ins (`sr-63/a11_part_b_prod/`, `sr-63/a11_abc_unified_prod/`).
