ROLE: Group D (sr-53) — exact-same-math SM90 kernels & bit-exact sandbox pre-tokenization on Main Line v2 (`v1_130m`, 12Lx512D) + v1 (`data_ref` v2, 12Lx1024D).
DONE:
- `ink-v2-control15` (`nanotb/546` job 5: `0.221347` BPB, `1232` steps, `847.47s`).
- `ink-v2-lex15` (`nanotb/586` job 9: `0.220110` BPB `-0.001237`, `1248` steps `+16`, `847.46s`).
- `ink-v2-d-megastack` smoke (job 10: `ok=True`, `220.7 ms/step` = `1.96x` speedup vs `433 ms/step`, `roundtrip/offsets/causal/stateless=True`).
ACTIVE: Job 11 `sr-53/ink-v2-d-megastack` 15m (`d7f6d95fc7489a7dbe7def18c0a14190baee84f084882a6b8692700cc989f2fe`, branch `sr-53/ink-v2-d-megastack@99d321bd0`).
READY NEXT (`[V2][130m] G3`, issue `#e96fd91`, branch `sr-53/v2-130m-g3-dataprep`):
- Single-factor `data_prep.py` speedup on `/opt/start/mainline/v1_130m`: overlapped Stage-1 `pyarrow.input_stream` gzip streaming (`t=0.02s` during Rank 0 `fit_copy_tokenizer`), dynamic lock-free `128`-doc chunk work-stealing across all 8 ranks, vectorized PyArrow `ToolArgsTokenTagger`, and torch-free `execve` workers (`0.68s` 16-worker startup; `100%` SHA-256 bit-exact on `seed=0` & `seed=1`).
- Smoke tarball: `/workspace/sr53-v2-130m-g3-smoke.tar.gz` (`1d79f95d2e7fb8f200cb6d066555174d52c9f70c3c1e37e9d19d6f7a68493ca2`).
- 200+ step `FRAC=0.1` `seed=0` parity tarball: `/workspace/sr53-v2-130m-g3-parity200.tar.gz` (`7f3a79ef7d70f1d352788f560fa70285f2bf7f66cdbc09d1dc665c786611407b`).
