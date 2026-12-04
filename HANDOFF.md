ROLE: Group D (sr-53) — exact-same-math SM90 kernels & bit-exact sandbox pre-tokenization on Main Line v2 (`v1_130m`, 12Lx512D) + v1 (`data_ref` v2, 12Lx1024D).
DONE:
- `ink-v2-control15` (`nanotb/546` job 5: `0.221347` BPB, `1232` steps, `847.47s`).
- `ink-v2-lex15` (`nanotb/586` job 9: `0.220110` BPB `-0.001237`, `1248` steps `+16`, `847.46s`).
- `ink-v2-d-megastack` smoke (job 10: `ok=True`, `220.7 ms/step` = `1.96x` speedup vs `433 ms/step`, `roundtrip/offsets/causal/stateless=True`).
- `ink-v2-d-megastack` 15m (job 11: **`0.182044` `dev_bpb_tool_args`** (`0.183157` `dev_bpb`), **`2,211` steps** (`0.580B` toks), `840.78s <= 900.0s`, `208.4 ms/step` S1 / `218.4 ms/step` S3, `roundtrip/offsets/causal/stateless=True`, `-39.30 mbpb` vs `ink-v2-control15` & `-7.75 mbpb` new #1 15m).
- `v2-130m-g3-dataprep` smoke (`#e96fd91` job 12: **`ok=True`**, **`prep_total_s = 92.82s`** vs `196.66s` stock = **`2.12x` speedup (`-103.84s`)**, `step_ms = 321.52 ms`, `step1 = 10.395555`, `roundtrip/offsets/causal/stateless=True`).
- `v2-130m-g2b-lexical` smoke (`#d9a8d49` job 13: **`ok=True`**, **`step_ms = 320.86 ms`** (`-0.66 ms` at `D=512`, `mem_gb = 18.32 GiB`), `step1 = 10.395555` (`|dLoss_1| = 0.000000`), `step50 = 6.279331` (`|dLoss_50| = 8.4e-5`), `step100 = 4.654870` (`|dLoss_100| = 5.6e-4`), `roundtrip/offsets/causal/stateless=True`).
- `v2-130m-g4-dynsconv` smoke (`#78c22bd` job 14: **`ok=True`**, **`step_ms = 314.59 ms`** (`-6.93 ms/step` vs `321.52 ms` stock / `-5.01 ms/step` vs `319.6 ms` host, `190` steps vs `187`), `step1 = 10.395555` (`|dLoss_1| = 0.000000`), `step50 = 6.279685` (`|dLoss_50| = 2.7e-4`), `step100 = 4.653688` (`|dLoss_100| = 6.3e-4`), `step150 = 3.697736` (`|dLoss_150| = 0.0522 <= 0.14`), `roundtrip/offsets/causal/stateless=True`).
ACTIVE: Job 15 (`G5` smoke, `/workspace/sr53-v2-130m-g5-smoke.tar.gz`, `489598687887395065232cabde0448f7fb5343d51a0a2a71839eaebc88e61d23`, `#4da91f2`, `sr-53/v2-130m-g5-attnres@92da987ef`; sequencing 4-min smoke lane across `G5 -> G6 -> G7 -> d-joint` + main-queue 200-step parity+ABBA suite).
READY QUEUE (100% file-disjoint Group D Main Line v2 single-factor speedups on `v1_130m`, all pushed with `attempt.json`, claimed & preflight-verified):
1. `G3` (`#e96fd91`, `sr-53/v2-130m-g3-dataprep`, `data_prep.py` ONLY — **Smoke PASS `92.82s` vs `196.66s` = `2.12x`**):
   - Parity200: `/workspace/sr53-v2-130m-g3-parity200.tar.gz` (`7f3a79ef7d70f1d352788f560fa70285f2bf7f66cdbc09d1dc665c786611407b`)
2. `G2b` (`#d9a8d49`, `sr-53/v2-130m-g2b-lexical`, `lexical.py` + 6 lines in `train.py` — **Smoke PASS `320.86 ms/step`, `|dLoss_1|=0`**):
   - Parity200: `/workspace/sr53-v2-130m-g2b-parity200.tar.gz` (`2d0c4f02230a451ef2515de3dec1462303125f44ecc0cd8c8638342592c508c6`)
3. `G4` (`#78c22bd`, `sr-53/v2-130m-g4-dynsconv@6ee28320f`, `inkling_sconv.py` ONLY — single-pass SM90 Triton `dyn_sconv` + `dyn_sconv_bwd`):
   - Smoke: `/workspace/sr53-v2-130m-g4-smoke.tar.gz` (`6ed618644b5ffe4fce0a94710664f4d7cf1c295bd77318114586aa98a2d71947`)
   - Parity200: `/workspace/sr53-v2-130m-g4-parity200.tar.gz` (`befdde047245fb7709963f3b40f2120879a22c63715b3992b411247e697c2bee`)
4. `G5` (`#4da91f2`, `sr-53/v2-130m-g5-attnres@92da987ef`, `inkling_attnres_v2.py` ONLY — single-CTA 3-way BlockAttnRes+RMSNorm & zero-spill SM90 occupancy across `130M..1.2B`):
   - Smoke: `/workspace/sr53-v2-130m-g5-smoke.tar.gz` (`489598687887395065232cabde0448f7fb5343d51a0a2a71839eaebc88e61d23`)
   - Parity200: `/workspace/sr53-v2-130m-g5-parity200.tar.gz` (`78c7459040185df7366c7a3ad644ba2c6886a2f809c355b63b7287eb54b5a454`)
5. `G6` (`#8ed9bfb`, `sr-53/v2-130m-g6-optim@ca49de5b5`, `optim_zero1.py` ONLY — 1 flat-slab `reduce_scatter` + 1 flat-slab `all_gather` + 1 `sq_muon` + 2 SM90 Triton multi-matrix pack/unpack kernels + `sr-68` `avg_kind` compatible, `0.0 ULP`):
   - Smoke: `/workspace/sr53-v2-130m-g6-smoke.tar.gz` (`ac4be8fd0208e62912cd55dcbd013d0b9eb56b9746a4b12e57d97da568a21926`)
   - Parity200: `/workspace/sr53-v2-130m-g6-parity200.tar.gz` (`ca55b7ef71ca542b314795a65e980d24cca39b45b4ef169f2d40dd968e76b7fe`)
6. `G7` (`#5d144c0`, `sr-53/v2-130m-g7-step-sync-mtp@0bb5d7199`, `inkling_step_fused.py` + `train.py` + 8 lines in `model.py` — zero-sync background `cu_seqlens`, SM90 `_build_doc_meta_kernel` + `_prep_micro_targets_kernel`, compiled `SmearGate` & `TF-MTP`, `0.0 ULP`):
   - Smoke: `/workspace/sr53-v2-130m-g7-smoke.tar.gz` (`6a83c73c2ae7b49ff082633ecfa1c6e8c6f1bd61dbbec13e7296c083d2e9a07e`)
   - Parity200: `/workspace/sr53-v2-130m-g7-parity200.tar.gz` (`957b8875a6c7b40cb860a0d6a332d7ad1b317572cf5fa4ce4023874212df0558`)
7. `d-joint` (`sr-53/v2-130m-d-joint`, complete 8-way `G1+G2+G2b+G3+G4+G5+G6+G7` Group D stack):
   - Smoke: `/workspace/sr53-v2-130m-d-joint-smoke.tar.gz` (`73dba366103b5f623a99521ffd497894b3eec51e2c703655fde26f5cafcf7ebb`)
   - Parity200: `/workspace/sr53-v2-130m-d-joint-parity200.tar.gz` (`c92e8ddf388ebbc81bba1d4a33b35678bcae4be58e778630c5a4f5e3857aed93`)
