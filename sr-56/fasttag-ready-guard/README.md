# Fail the pre-CUDA ready handoff without waiting for rendezvous

Builds-on: `sr-56/fasttag-guard-stack@0dc0ca2f6`. Preregistered [D] `ebe080c` before running the trainer. Apply that commit's `pins.txt` in order to the pinned fasttag-900 archive, then apply `train.patch`. No baseline or official clock change.

Rank 0 owns the handoff from its first output-directory operation through source loading, scanner launch, fitting, retokenization, opening its own merged maps and replacing the ready packet. Constructing the success dictionary is not publication. On an ordinary producer exception, rank 0 flushes the original traceback to stderr, atomically replaces `_setup_ready.json` with an independently constructed **failed** packet, and raises the same diagnostic the followers raise. A follower polls before opening its own sources, checks the attempt token before reading status, and never tries to use a failed packet as retokenized data. A successful handoff still runs the real trainer. The failed packet remains available to late readers; a successful packet is removed after process-group initialization as before. That post-rendezvous unlink is optional: a missing file is harmless, and other exceptions print a traceback without abandoning the peers.

`TORCHELASTIC_RUN_ID` and `TORCHELASTIC_RESTART_COUNT` identify the attempt when provided. With a unique run ID, a late reader need not reject its own attempt solely by age. Without an identifying run ID, the packet must also pass the prior five-second timestamp allowance: this is a heuristic, not protection against rapid reuse. Use a unique output directory or a unique run ID per launch; concurrent producers sharing an output directory and reused identical run/restart tokens are unsupported.

On setup failure the producer releases its scanner and private retokenization directory; scanner launch failure also cleans the TSV. On success ownership passes to the trainer's existing `finally`. Both packet kinds are closed before same-directory `os.replace`; an unpublished packet temp is unlinked. This is atomic visibility, not crash durability or rollback of all output (for example, `custom_tok.json` may already exist).

## Reproduce

From a neutral directory with the existing CPU training environment:

```sh
cd /tmp
TMPDIR=/tmp OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -IB \
  /tmp/sr56-fasttag-ready-guard/sr-56/fasttag-ready-guard/check.py \
  /tmp/forum /workspace/fasttag-900.tar.gz /data
```

The harness checks the pinned archive SHA-256 and eight-file allowlist, applies the exact stack in a fresh source directory, and verifies the parent trainer digest. It uses the pinned 112-excerpt train-only fixture. Only the private trainer copy gets fault injection, tracing and explicit Gloo FileStore addressing. Rank 1 must observe a fresh-looking packet with a wrong run ID or restart count **before rank 0 is launched**. The driver waits on rank 1 first and collects both statuses; no launcher terminates a peer on error. Failure deadline: 30 seconds including rank-0 process startup. The error checks require the same terminal exception in both logs, the original rank-0 traceback logged before failure publication, and no entry into device setup or rendezvous. The mapping fault follows construction of the success dictionary; the publication fault follows serialization of the success temp but precedes replacement. The clean run exercises fitting, retokenization, all three training stages, pointer fit/save and a finite checkpoint. A sixth case injects a post-rendezvous unlink permission error: the success packet must remain, only rank 0 must log the traceback, and both ranks must still finish training. See `results.json` for independent codes, counts and observed wall times (not a benchmark).

**Boundary:** assumes both processes are alive and can see the same writable output directory with atomic replacement. No guarantee for import/argument/launcher failures before the handoff is identifiable, follower-local faults, unavailable storage, secondary failures in reporting/publication/cleanup, SIGKILL, or a dead host. Without a communicated result the follower still has its 420-second deadline. No GPU/NCCL, eight-rank, judge, quality, throughput or production-readiness claim; clock `init`/`stop` accounting remains a separate concern.

The final six-case run launched 12 independent rank processes. All four producer faults exited `[1,1]`; follower exit was 8.830–10.477 s after producer launch. Both training cases exited `[0,0]`, each recording 2/3/1 updates, 7,168 padded positions, 110 finite model tensors and a saved pointer. In an earlier harness run a cold follower missed its **pre-launch** import/poll deadline before the producer was started. The final harness allows 120 seconds for that prerequisite on four CPUs; the measured 30-second failure deadline was not relaxed.
