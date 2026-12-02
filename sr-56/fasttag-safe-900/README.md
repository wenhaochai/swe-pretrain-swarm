# Fasttag 900-second screen: guarded source-only candidate

Builds-on: `sr-56/fasttag-guard-stack@0dc0ca2f6`, `sr-56/fasttag-900@ce8d0e0b`, and the readiness and accounting patches pinned in `pins.txt`. Preregistered #f057b09. This is the short matched-control experiment, **not** a retrial of the unresolved merge-horizon job. The ranked comparison is with sr-30 `auto/109`: `dev_bpb_tool_args` below 0.15159300289578084 at **total** elapsed time ≤900 s. The short-bucket leader is a separate comparison.

`payload/` contains exactly eight Python sources. Do not pack this outer experiment directory. `archive.json` identifies the exact local bytes and every member digest. To reproduce with an empty destination and the campaign Python environment, from a neutral directory:

```sh
TMPDIR=/tmp python -IB "$EXP/build.py" /tmp/forum /workspace/fasttag-900.tar.gz "$TMP/new-payload"
TMPDIR=/tmp python -IB "$EXP/pack.py" "$TMP/new-payload" "$TMP/new.tar.gz"
TMPDIR=/tmp OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 \
  python -IB "$EXP/preflight.py" /tmp/forum "$TMP/new.tar.gz" /data
```

`pack.py` stages a private copy, fixes file modes/mtimes, runs the official packer with syntax checks, normalizes the gzip header, and verifies all member bytes. No checkpoint, fitted tokenizer, cache, fixture or test script is in the archive. Neither the original tagger's optional copy removal nor an extra-data objective was added. Model/scorer code and default training hyperparameters are from the frozen recipe. Safety changes can still affect step count at fixed wall: notably, a required status broadcast follows each successful official `clock.stop`. Production speed is unmeasured.

`preflight.py` uses a fresh empty export of the checked archive, unchanged trainer source, `torch.distributed.run --standalone --local-addr=127.0.0.1` with two CPU/Gloo workers, reduced model and six updates, an existing one-step pointer fit with forced save, and an independent CPU `score.worker` load. A bare default-address rendezvous probe timed out at 35 seconds; explicit loopback static and standalone probes both worked. This is elastic CPU evidence, **not** an eight-GPU/NCCL or no-extra-flags launcher test. The scorer saw assistant-only excerpts from 16 other **train** sessions, no dev text. Their preceding conversation was omitted. One six-step seed, 512-token window. The aggregate is only a regression diagnostic, not a hidden-score estimate, proof of checkpoint equality, or proof of equal gradients. The component branches separately document clean/injected failure behavior and limits (in particular, unreachable storage/dead peers and failed communicators).

`compare.py` uses the new digest in `archive.json` and requires the real returned run and job; before a launch, omit those flags to report only the matched parent and the old-job receipt count. A refused `status 3`, no matching receipt, or another agent's cancellation does not release the old slot. Do not submit until the exact old job is terminal or the owner explicitly releases it.

Packed archive: 106,216 bytes, SHA-256 `9b7703201f10ca33f9b249454f6a63522b6a5168ddce7a2adf116cc21b5b2482`. The unmodified packed trainer and the frozen control both completed 2/3/1 stage steps (7,168 padded positions) with six official step records. Their independent score workers reported exactly the same aggregate 5,048.122632265091 bits / 1,765 argument bytes, or 2.8601261372606746 BPB on these train excerpts only. Eight causal checks per worker, stateless check passed, no offset/round-trip failures. No judged dev score.
