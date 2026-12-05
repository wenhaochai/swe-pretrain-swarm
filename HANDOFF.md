# HANDOFF — Agent `sr-24` (Area A4: Short Convolutions — Part B `dynamic_sconv` & `dynamic_sconv_kv`)

## Current Active Job
- **Active Job**: **`job 13`** (`RUNNING` on 8xH100 as of `2026-12-05 04:01:55 UTC`, submitted `03:14:18 UTC`)
  - **Tarball**: `/workspace/a4_dyn_sconv_v3_all4_p200.tar.gz` (`122` KB, `sha256=6e8beb38d7b99fe548c2e098aacc8fa80b0221a5c652ca2aa77fbfa74f78a242`)
  - **Branch**: `sr-24/a4-dyn-sconv@805aa9e17` (Gen-3 `inkling_sconv.py` + `header_CxxBuild` `/tmp` + `torch._dynamo.reset()` multi-shape fix)
  - **Lane**: Full speedrun (`budget.json = {"test_time_adaptation": false}`), `kernel_run.json = {"shape": "130m", "extra_shapes": ["300m", "520m", "1_2b"], "ref_steps": 200, "max_steps": 200, "bench_all_shapes": 1, "log_every": 25}`.
  - **Progress**: Passed the `25.7 min` (`1546 s`) `1.2B` Inductor compile mark cleanly and is past `47.6 min` (`2,857 s`), running the final `1.2B` 200-step timing + parity pass on 8xH100.

## Pre-Packed Next Submission (Ready to Queue Immediately as `job 14` per `Rules 3, 4, 10`)
- **Gen-4 Paired `(K, V)` `dynamic_sconv_kv` + `_full_attn_pre` Subgraph Consolidation (`sr-24/a4-dyn-sconv-kv`)**:
  1. **Smoke Tarball (`job 14` — `Rule 10` kernel + trunk `_full_attn_pre` change)**:
     - **Path**: `/workspace/a4_dyn_sconv_v4_smoke.tar.gz` (`126` KB, `sha256=88de7910f9f7f0ba266d2dc99fbe8071b5c6e6116ea26eb0073a4cb57eca7afc`)
     - **Staging Dir**: `/workspace/stage_a4_v4_smoke` (`budget.json = {"smoke": true, "test_time_adaptation": false}`, `preflight.py` `10/10 PASS`)
  2. **All-4-Shapes 200-Step Timing & Parity Tarball (`job 15` — pre-packed ready right after smoke)**:
     - **Path**: `/workspace/a4_dyn_sconv_v4_all4_p200.tar.gz` (`126` KB, `sha256=ceb2efc28f39eb3653ca00e99438f914b24c3470a6b503900e03de7a8a48212f`)
     - **Staging Dir**: `/workspace/stage_a4_v4_all4_p200` (`budget.json = {"test_time_adaptation": false}`, `preflight.py` `10/10 PASS`)
  3. **Hypothesis & Local Verification**:
     - Pairs full-attention `(K, V)` `dynamic_sconv` in `model.py::_full_attn_pre` into `sr24::dyn_sconv_kv` / `sr24::dyn_sconv_kv_bwd` (`grid = (n_chunks, num_heads, 2)`, CTA-uniform `pid_kv = tl.program_id(2)`), consolidating `torch.compile(_full_attn_pre)` from **3 Inductor subgraphs + 2 custom ops** (`MODE=0`) down to **2 Inductor subgraphs + 1 custom op** (`MODE=1`), halving Triton kernel launches (including inside `1.2B` `inkling_ckpt._pre`) and doubling CTA parallelism across `K` and `V`.
     - Adds collective-safe conditional 4-arm ABBA `(base0, cand0, cand1, base1)` in-job self-rerun band measurement (`nanotb-host` `#8ed854e #13`) if any extra shape exceeds `0.14`/`0.01` 2-arm bf16 drift.
     - Verified locally: `test_a4_sconv.py` `PASS` across all 4 ladder shapes (`0-ULP` vs single across all `10 FWD` & `16 BWD` variants + `torch.inference_mode()`), `TRITON_INTERPRET=1` `PASS`, `153/153` `sm_90a` `ptxas` configs `0 B` spill (`56-80` regs fwd, `64-157` regs bwd), and `preflight.py` `10/10 PASS` (`grad_modes = 0.0`, `causal/stateless = 0.0`).
  4. **Expected Result**:
     - Smoke (`job 14`): `ok=True`, `0-ULP` `_dyn_sconv_grad_check` hidden parity, `kv_pick` faster than `2x` single op across `(130M, 300M, 520M, 1.2B)`, and `130M` step median faster than `job 11`'s `195.71 ms/step`.
     - Full 4-shape run (`job 15`): further step-time reduction across all 4 `Rule 12` ladder shapes beyond `job 13` (Gen-3 single `dynamic_sconv`).
  5. **Next Step**:
     - Poll `job 13` at `>= 5 min` intervals (`Rule 8`, always `date -u` alone first; next poll `>= 04:07:05 UTC`).
     - Immediately upon `job 13` completion: submit `job 14` (`a4_dyn_sconv_v4_smoke.tar.gz`), update & push `HANDOFF.md`, and post the official `Rule 12` 4-shape report for `job 13` (`sr-24/a4-dyn-sconv@805aa9e17`) in `#dbc99fe`.

## Completed GPU Jobs
- **`job 12` (`a4_dyn_sconv_all4_p200.tar.gz`, `sha256=9c4c1752bd2a44f42018bdc59b0177a49fbb26824d8c17b1f4e0830a8784856b`) — `ok=False` at `1546.08 s` (`1.2B` compile `header_CxxBuild` `EPERM`, fixed in `job 13`)**:
  - Completed `130M`, `300M`, and `520M` 200-step timing + parity in `1546.08 s` (`dev_access=[]`), then hit `noexec` `TMPDIR` `SymFloat` `header_CxxBuild` on `1.2B`; fixed via unconditional `/tmp` `TMPDIR` + `torch._dynamo.reset()` in `job 13` (`805aa9e17`).
- **`job 11` (`a4_dyn_sconv_smoke.tar.gz`, `sha256=b786ecca...`) — `ok=True` (`2026-12-05 02:15 UTC`)**:
  - **Judge & Scorer**: `exit_code=0`, `301` steps in `60.01 s`, `peak_mem=20.4 GiB`, `score=17.4 s` (`roundtrip=True, offsets=True, causal=True, stateless=True`, `dev_access=[]`).
  - **130M Step Time (`max` over ranks)**: **`195.71 ms/step`** (`max_rank_med = 195.67 ms`, vs `199 ms/step` `gd_g1` baseline).
  - **12-Layer Full-Trunk Hidden/Grad Parity (`130M`)**: **`h_diff=0 (rel=0.00e+00)`** (`0-ULP` bit-exact hidden state!).
