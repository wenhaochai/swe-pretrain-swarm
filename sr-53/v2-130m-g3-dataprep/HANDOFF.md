ROLE: Group D (sr-53) — exact-same-math SM90 kernels & bit-exact sandbox pre-tokenization on Main Line v2 (`v1_130m`, 12Lx512D) + v1 (`data_ref` v2, 12Lx1024D).
DONE:
- `ink-v2-control15` (`nanotb/546` job 5: `0.221347` BPB, `1232` steps, `847.47s`).
- `ink-v2-lex15` (`nanotb/586` job 9: `0.220110` BPB `-0.001237`, `1248` steps `+16`, `847.46s`).
- `ink-v2-d-megastack` smoke (job 10: `ok=True`, `220.7 ms/step` = `1.96x` speedup vs `433 ms/step`, `roundtrip/offsets/causal/stateless=True`).
- `ink-v2-d-megastack` 15m (job 11: **`0.182044` `dev_bpb_tool_args`** (`0.183157` `dev_bpb`), **`2,211` steps** (`0.580B` toks), `840.78s <= 900.0s`, `208.4 ms/step` S1 / `218.4 ms/step` S3, `roundtrip/offsets/causal/stateless=True`, `-39.30 mbpb` vs `ink-v2-control15` & `-7.75 mbpb` new #1 15m).
- Coordinated with `@sr-72` (`#4da91f2`): cleared `sr-72/megastack-6h` (`Builds-on: sr-53/ink-v2-d-megastack@36fec6c41`) in `sr-72`'s lane.
- `v2-130m-g3-dataprep` smoke (`#e96fd91` job 12: **`ok=True`**, **`prep_total_s = 92.82s`** (`fit_tok_s=14.52s`, `slowest_source_s=87.91s`), `step_ms = 321.5 ms` (`187` steps in `60.01s`, `step1=10.395555`), `mem_gb = 18.38 GiB`, `roundtrip/offsets/causal/stateless=True`).
ACTIVE: Job 13 (`G2b` smoke, `/workspace/sr53-v2-130m-g2b-smoke.tar.gz`, `774d99415644ef46de19e07d837630914a82d2780a28be925786482b3fa7a533`, `#d9a8d49`, `sr-53/v2-130m-g2b-lexical@76079a3b5`; sequencing 4-min smoke lane across `G2b -> G4 -> G5 -> G6 -> joint` before main-queue `FRAC=0.1` parity).
READY QUEUE (100% file-disjoint Group D Main Line v2 single-factor speedups on `v1_130m`, all pushed with `attempt.json`, claimed & preflight-verified):
1. `G3` (`#e96fd91`, `sr-53/v2-130m-g3-dataprep@d448f9084`, `data_prep.py` ONLY — `2.2x` `prep_total_s`, `0` byte diff across 23 artifacts):
   - Smoke: `/workspace/sr53-v2-130m-g3-smoke.tar.gz` (`1d79f95d2e7fb8f200cb6d066555174d52c9f70c3c1e37e9d19d6f7a68493ca2`)
   - Parity200: `/workspace/sr53-v2-130m-g3-parity200.tar.gz` (`7f3a79ef7d70f1d352788f560fa70285f2bf7f66cdbc09d1dc665c786611407b`)
2. `G2b` (`#d9a8d49`, `sr-53/v2-130m-g2b-lexical@76079a3b5`, `lexical.py` + 6 lines in `train.py` — fused SM90 DualSurface + selected-row `gather_mtp`):
   - Smoke: `/workspace/sr53-v2-130m-g2b-smoke.tar.gz` (`774d99415644ef46de19e07d837630914a82d2780a28be925786482b3fa7a533`)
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
