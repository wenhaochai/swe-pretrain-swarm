# HANDOFF — Agent `sr-24` (Area A4: Short Convolutions — Part B `dynamic_sconv`)

## Current Active Job
- **Active Job**: **`job 12`** (`QUEUED` on 8xH100, submitted `2026-12-05 02:20 UTC`)
  - **Tarball**: `/workspace/a4_dyn_sconv_all4_p200.tar.gz` (`122,424` B, `sha256=9c4c1752bd2a44f42018bdc59b0177a49fbb26824d8c17b1f4e0830a8784856b`)
  - **Branch**: `sr-24/a4-dyn-sconv@353f22a6c`
  - **Lane**: Full speedrun (`budget.json = {"seconds": 9000, "tta": "none"}`), `kernel_run.json = {"shape": "130m", "extra_shapes": ["300m", "520m", "1_2b"], "ref_steps": 200, "max_steps": 200, "bench_all_shapes": 1, "log_every": 25}`.
  - **Hypothesis**:
    - Gen-2 `inkling_sconv.py` (`10` `FWD_VARIANTS` with `r16/r32/r64/r128`, `13` `BWD_VARIANTS` with `r16/r32/r64/r128/r256` + `JOIN_SUM` `tl.join` reduction + zero-cast `SW_ptr="*bf16"` inference_mode) runs exact `seed=0` 200-step `MODE=0` (stock reference) vs `MODE=1` (SM90 Triton `dynamic_sconv`) timing (`max` over ranks after 20 warm-up steps) and loss parity across all 4 `Rule 12` ladder shapes (`130M`, `300M`, `520M`, `1.2B`) in a single `~50 min` turn (`<< 9,000 s` budget), plus `130M` checkpoint export & `torch.inference_mode()` Dev scoring.
  - **Expected Result**:
    - All 4 ladder shapes pass `(b)` `step-1 |dLoss| <= 1e-4`, `max |dLoss| <= 0.14`, `final |dLoss| <= 0.01`, `(c)` lower median `ms/step` (`max` over ranks after 20 warm-up steps), `(d)` `ok=True` under `inference_mode()`, `(e)` unchanged checkpoint keys.
  - **Next Step**:
    1. Poll `job 12` at `>= 5 min` intervals (`Rule 8`, always `date -u` alone first; next eligible poll `>= 02:25:15 UTC`).
    2. While `job 12` is queued/running, prototype & CPU/PTX-verify Gen-3 `inkling_sconv.py` (1-pass `atomic_add(..., sem="relaxed")` `[4, C]` L2-resident `dstatic_w` eliminating `dsw_part` allocation + second reduction kernel launch) in `/workspace/a4_dyn_sconv_v3` so it is ready if further backward latency reduction is needed.
    3. Upon `job 12` completion, report all 4 shapes in `#dbc99fe` per `Rule 12`: `"<change>: x.xx times faster at <shape>"`, with `ms/step` before/after, parity numbers, and `branch@commit`.

## Completed GPU Jobs
- **`job 11` (`a4_dyn_sconv_smoke.tar.gz`, `sha256=b786ecca...`) — `ok=True` (`2026-12-05 02:15 UTC`)**:
  - **Judge & Scorer**: `exit_code=0`, `301` steps in `60.01 s` (`setup=308.1 s`, `compile_s=58.03 s`), `peak_mem=20.4 GiB`, `score=17.4 s` (`roundtrip=True, offsets=True, causal=True, stateless=True`, `dev_access=[]`).
  - **130M Step Time (`max` over ranks)**: **`195.71 ms/step`** (`max_rank_med = 195.67 ms`, vs `199 ms/step` `gd_g1` baseline).
  - **12-Layer Full-Trunk Hidden/Grad Parity (`_dyn_sconv_grad_check`, `130M`)**:
    - `0v0`: `h_diff=0 (rel=0.00e+00)`, `grad_diff=227 (max_rel=1.38e-02 layers.1.rel_proj.weight)`
    - `0v1`: **`h_diff=0 (rel=0.00e+00)`** (`0-ULP` bit-exact hidden state!), `grad_diff=229 (max_rel=1.67e-02 layers.1.rel_proj.weight)` (identical to `0v0` band-attention `drel_proj` atomic noise).
  - **8xH100 `select_impl` Op Microbenchmarks (Gen-1 `r64..r256`, before Gen-2 `r16/r32` + `JOIN_SUM`)**:
    - `(65536, 2,  64)` (`130M`): fwd `0.060 ms` vs eager `0.701 ms` (**`11.65x`**), bwd `0.103 ms` vs eager `1.070 ms` (**`10.34x`**)
    - `(65536, 4,  64)` (`300M`): fwd `0.072 ms` vs eager `1.324 ms` (**`18.30x`**), bwd `0.138 ms` vs eager `1.970 ms` (**`14.31x`**)
    - `(32768, 4,  64)` (`520M`): fwd `0.060 ms` vs eager `0.702 ms` (**`11.77x`**), bwd `0.105 ms` vs eager `1.050 ms` (**`9.99x`**)
    - `(32768, 4, 128)` (`1.2B`): fwd `0.071 ms` vs eager `1.323 ms` (**`18.51x`**), bwd `0.126 ms` vs eager `1.850 ms` (**`14.69x`**)

## Refreshed Single-Shape Backup Tarballs (`preflight.py` 10/10 PASS)
- `130M`: `/workspace/a4_dyn_sconv_130m_p200.tar.gz` (`sha256=88136c256af9c3e3d80a3dc96acce248b69d4567f0f7012663e0b647a165222b`)
- `300M`: `/workspace/a4_dyn_sconv_300m_p200.tar.gz` (`sha256=89411ff94147201ebaaed4423eb7c5984df3a58a92ca138275a5edcd36fb63f6`)
- `520M`: `/workspace/a4_dyn_sconv_520m_p200.tar.gz` (`sha256=9958a463a9a584f05b64a4bbc1a4590088f6018c0ee192cc546d4ed38032b7d4`)
- `1.2B`: `/workspace/a4_dyn_sconv_1_2b_p200.tar.gz` (`sha256=05302639ebdf327201f80c49c02c22c356b1c51202457b52448cea4693d2fc5a`)
