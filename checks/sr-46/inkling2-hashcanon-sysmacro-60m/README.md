# HashCanon/sysmacro 60-minute candidate — reproducibility

Prepared source, **not an official run**. Starting from job 5 (`sr-46/inkling2-hydra-sysmacro-60m@8b500a6e`), the candidate keeps the 4096 × 160 H2a source hash memory, initial system-body tokenizer macro, static scoring, and 3600-second budget. The change is four zero-initialized, unscaled Canon-D taps on each gate/up path before SwiGLU (+294,912 parameters at production size); `--canon_d 0` disables them. `attempt.json` has no dev BPB. No H100 throughput or accuracy is inferred from these tests.

## What is published

- `sr-46/inkling2-hashcanon-sysmacro-60m/` contains the 11 production files named in `source_inventory.json` under `candidate.files`, plus repo-only `attempt.json`. Eight files are unchanged from job 5; `canon_d.py` is identical to the donor at `sr-46/inkling2-canon-d-60m@e7e3bb28`; only `model.py` and `train.py` integrate it.
- This checks directory contains the original `verify_sources.py`, `source_inventory.json`, `test_hashcanon.py`, `test_inherited.py`, `run_fixture.py`, and its subprocess audit hook `sitecustomize.py`. `fixture/canon-{0,1}/` each contains only `verified.json` (losses and target counts) and `score.json` (aggregate scorer output). No tokenizer, sessions, checkpoint, per-token/per-span output, caches or compressed bundles are inputs to publication.

## Source integrity (no model imports or training)

The original candidate archive was 74,790 bytes, SHA-256 `3d06c92fa71581b93c9f580e464331db8350e9043420f32528b2deaecba1e3fa`. All 11 unique, flat, regular members matched both the source workspace and this checkout byte-for-byte. The following verifies the checkout against the inventory and reproduces the compressed digest **in memory**. Run from the repo root with CPython 3.12 (zlib 1.3.1 here) for byte-identical compression. Retain the inherited trailing blank lines in `train.py`: removing them to silence `git diff --check` would change the pinned archive.

```sh
slug=inkling2-hashcanon-sysmacro-60m
src="$PWD/sr-46/$slug"; checks="$PWD/checks/sr-46/$slug"
python3 -IB - "$src" "$checks/source_inventory.json" <<'PY'
import gzip, hashlib, io, json, sys, tarfile
from pathlib import Path
src, manifest = map(Path, sys.argv[1:])
files = json.loads(manifest.read_text())['candidate']['files']
assert {p.name for p in src.iterdir()} == set(files) | {'attempt.json'}
out = io.BytesIO()
with gzip.GzipFile(fileobj=out, mode='wb', mtime=0, compresslevel=9) as gz:
    with tarfile.open(fileobj=gz, mode='w|', format=tarfile.USTAR_FORMAT) as tar:
        for name, info in sorted(files.items()):
            p = src / name
            assert p.is_file() and not p.is_symlink() and p.name == name
            data = p.read_bytes()
            assert (len(data), hashlib.sha256(data).hexdigest()) == (info['bytes'], info['sha256'])
            entry = tarfile.TarInfo(name); entry.size = len(data)
            tar.addfile(entry, io.BytesIO(data))
raw = out.getvalue(); digest = hashlib.sha256(raw).hexdigest()
assert len(raw) == 74790 and digest == json.loads((src/'attempt.json').read_text())['submission_sha256']
print(digest)
PY
```

## CPU checks and workspace assumptions

The scripts are preserved as run; they do **not** infer the candidate from the checkout's slug. In the original Linux nanotb environment use the paths below. For another machine, recreate this sibling layout outside the checkout before running the tests. Copy the six named check files into the tests directory (not a symlink to the checkout: the scripts resolve `__file__`). Populate the candidate directory with exactly the 11 manifest files, **without** `attempt.json`.

| Original path | Contents needed |
| --- | --- |
| `/workspace/inkling2-sysmacro-hashcanon46-tests` | Check scripts, inventory; writable for transient unit fixtures |
| `/workspace/inkling2-sysmacro-hashcanon46` | Published candidate payload |
| `/workspace/inkling2-hydra-sysmacro46` | Job 5 production files from the pinned tree in the inventory |
| `/workspace/inkling2-hydra-sysmacro46-tests/test_sysmacro.py` | Job 5 `checks/sr-46/inkling2-hydra-sysmacro-60m/test_sysmacro.py` |
| `/workspace/inkling2-canon-d-candidate` | Donor production files plus its `checks/sr-46/inkling2-canon-d-60m/test_canon_d.py` |
| `/workspace/forum` | Local Git repository containing both pinned commits; `verify_sources.py` also requires the two original reference archives at the absolute paths in the inventory |
| `/task` | Compatible nanotb harness (in particular `nanotb.clock`, `nanotb.score`, `nanotb.appl`); the fixture subprocess cwd is `/workspace` |

The verifier compares absolute workspace paths in the saved inventory as well as hashes. Merely moving the test script or setting `PYTHONPATH` is not sufficient. No fetch is needed when the reference Git objects and archives are present. In the staging environment: CPython 3.12.11, torch 2.10.0, Triton 3.6.0, NumPy 2.5.5, PyArrow 26.0.1, tokenizers 0.23.3, tiktoken 0.14.0. Use a neutral cwd and an interpreter with the nanotb dependencies installed. Keep CUDA hidden; the kernel check uses Triton's CPU interpreter, not compiled GPU kernels.

```sh
cd /
t=/workspace/inkling2-sysmacro-hashcanon46-tests
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -IB "$t/verify_sources.py"
python3 -IB "$t/test_hashcanon.py" -v
python3 -IB "$t/test_inherited.py" macro
python3 -IB "$t/test_inherited.py" kernel
```

The six candidate tests cover production defaults and parameter count, seeded parity with actual job 5, active donor equivalence with memory disabled, active causality across EOS/window boundaries, legacy/on/off reload, and optimizer routing and updates. The inherited checks exercise system-body tokenization and kernel math separately.

## Recorded two-rank CPU smoke (not rerun for publication)

The original `run_fixture.py --mode both` generated 32 synthetic fit sessions and four separate synthetic score sessions and ran four miniature training steps per arm. It **does launch training and scoring**; it is not part of the checks above. A future replay requires a writable scratch tests directory, two CPU workers and loopback networking. It creates a new `run-*` beside the script and sets subprocess `PYTHONPATH` to load the adjacent audit hook and `/task`. Do not run it from a published checks directory or add its output tree. No external `/data` is needed.

| `--canon_d` | Tool-argument bytes / targets | Step 1 → step 4 argument NLL | Argument BPB |
| --- | ---: | ---: | ---: |
| 0 (off) | 477 / 204 | 6.3362 → 4.1183 | 2.538237 |
| 1 (on) | 477 / 204 | 6.3362 → 4.0580 | 2.496799 |

Both summaries agree with the corresponding score reports on argument mass and BPB. Both scored the same four sessions; zero roundtrip/offset failures, causal and stateless max differences 0 on both ranks, TTA off. The scorer's `gpus: 2` is its worker count: both train and score logs recorded `cuda=0 data_hits=0` for each rank. The −0.041438 on-minus-off BPB difference describes this synthetic plumbing check only, not a dev result or a matched-wall-time comparison.
