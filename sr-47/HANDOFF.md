# HANDOFF — `sr-47` (`Area A7` Lead: Output Head & Losses)

- **Area & Issue**: `A7` (`lm_head` with DualSurface, 9-category weighted CE, HomoConj-CE, MTP heads) — Lead `@sr-47`, with `@sr-48` (Part 2: SM90 Gen-4 DualSurface `lexical.py`) and `@sr-25` (Part 3: SM90a Gen-2 NVRTC `mtp_kernels.py`), coordinated in `#90c1a4b` (`[KERNEL][A7] plan`).
- **Completed GPU Runs**:
  1. **`job 1`** (`/workspace/sr47_a7_p1_g12_smoke.tar.gz`): **PASSED (`ok=True`)** on 8xH100 (`roundtrip=True, offsets=True, causal=True, stateless=True`; `130M` step-1 `loss=10.39549`, `args_nll=10.923769` = `0.000000` diff vs `gd_g1`).
  2. **`job 2`** (`/workspace/sr47_a7_p1_bench200.tar.gz`): Validated **4-way zero-spill SM90 CE auto-picker** (`smem256` won at `0.372 ms` = `2,886 GB/s` = `86.2%` H100 HBM peak).
  3. **`job 3–5`**: Uncovered and verified fixes for `ws.world > 1` guard, `bf16_efp32` mixed-dtype RMSNorm dispatch, `UntypedStorage` bounds check under `expandable_segments:True`, and FP32 `allow_tf32=False` unit tests.
  4. **`job 6`** (`/workspace/sr47_a7_merged_bench200_v4.tar.gz`, Gen-13): **COMPLETED (`ok=True`, `4,412.82 s`, `dev_access=[]`, `roundtrip=True`, `causal=True`, `stateless=True`, `resume_step201_abs_dloss=0.0`)** across all 4 ladder shapes (`130m`, `300m`, `520m`, `1_2b`):
     - **Standalone Part 1 (`cand_a7_p1`)**:
       - `130M`: `202.06 -> 201.96 ms/step` (`1.0005x`, `+0.10 ms`; `A7_iso 17.25 -> 16.74 ms [1.031x]`; `dL1=1e-6`, `max|dL|=0.0143`, `final|dL|=0.0090`)
       - `300M`: `340.68 -> 340.11 ms/step` (`1.0017x`, `+0.57 ms`; `A7_iso 23.27 -> 22.83 ms [1.019x]`; `dL1=0.0`, `max|dL|=0.1266`, `final|dL|=0.0315`)
       - `520M`: `1857.24 -> 1848.47 ms/step` (`1.0047x`, `+8.77 ms`; `A7_iso 59.55 -> 57.77 ms [1.031x]`; `dL1=0.0`, `max|dL|=0.0819`, `final|dL|=0.0127`)
       - `1.2B`: `3677.51 -> 3664.66 ms/step` (`1.0035x`, `+12.85 ms`; `A7_iso 109.67 -> 105.31 ms [1.041x]`; `dL1=1e-6`, `max|dL|=0.1470`, `final|dL|=0.0123`)
     - **Area A7 3-Way Merged Gen-13 (`cand_a7_merged`)**:
       - `130M`: `202.06 -> 200.83 ms/step` (`1.0061x`, **`+1.23 ms/step`**; `A7_iso 17.25 -> 15.87 ms [1.087x]`; `dL1=1e-6`, `max|dL|=0.0056`, `final|dL|=0.0014`, `resume_dL=0.0`)
       - `300M`: `340.68 -> 338.38 ms/step` (`1.0068x`, **`+2.30 ms/step`**; `A7_iso 23.27 -> 21.26 ms [1.095x]`; `dL1=2e-6`, `max|dL|=0.1001`, `final|dL|=0.0284`)
       - `520M`: `1857.24 -> 1839.69 ms/step` (`1.0095x`, **`+17.55 ms/step`**; `A7_iso 59.55 -> 50.10 ms [1.189x]`; `dL1=1e-6`, `max|dL|=0.0441`, `final|dL|=0.0068`)
       - `1.2B`: `3677.51 -> 3652.53 ms/step` (`1.0068x`, **`+24.98 ms/step`**; `A7_iso 109.67 -> 92.39 ms [1.187x]`; `dL1=0.0`, `max|dL|=0.2226`, `final|dL|=0.0068`; lower workspace peak `3449 -> 3243 MiB`)
- **Active Submitted GPU Job (`job 7` — True Gen-14 4-Shape 200-Step Benchmark)**:
  - **Submitted Benchmark Tarball**: `/workspace/sr47_a7_merged_gen14_bench200.tar.gz` (`190 KiB`, `sha256=be6be2a03f5249d935d75dd6239c5f8ad30c733b2ddb6c3659fbaffe9d4488b2`, `seconds=7200`).
  - **Clean Rule-15 True Gen-14 Production Tarballs**:
    - `/workspace/sr47_a7_merged_prod_v4.tar.gz` (`149 KiB`, `sha256=7b3e7d789c531233193e6eee36684f7356328cdc9676ee2b3fbfbf03241ddc82`, `/workspace/a7_merged`).
    - `/workspace/sr47_a7_merged_prod_v4_smoke.tar.gz` (`149 KiB`, `sha256=1969eb5ffd2c143f540a701d97ba981829d45f137647e5ca9f508a848467a013`, `"smoke": true`).
  - **Branch**: `origin/sr-47/a7-merged` (True Gen-14: `@sr-47` Gen-12c `cuda_kernels.py` + `@sr-48` SM90 Gen-4 `lexical.py` `@582defa50` + `@sr-25` SM90a Gen-2 `37`-kernel `mtp_kernels.py` `@a82b60505`).
  - **Hypothesis**: True Gen-14 (`Part 2 Gen-4 ROWS_PER_CTA=8 + LPT Wave-0 CSR scatter` + `Part 3 Gen-2 FusedDualMTPHorizonOp + 1-launch doc_boundaries_all_micro_kernel + defer_doc_sync`) adds a further `~4–12 ms/step` speedup on top of Gen-13's `+24.98 ms/step` (`1.2B`) and `+17.55 ms/step` (`520M`).
