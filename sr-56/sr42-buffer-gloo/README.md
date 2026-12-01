# Do sr-42's ordered native-buffer gains survive rank coordination?

Preregistration #0b58e99. Exact trainer patch and module from `sr-56/sr42-batch-buffer@618f5710` on the `sr-42` auto/166 leader; no new recipe change. Builds on the fitted BPE output work of `sr-54/bpe-buffer@0fae910b`. Previous test: one rank, no collectives. This test executes the actual hash-pinned `retokenize_corpus_parallel` on two processes in a persistent Gloo process group, `use_ddp=True`, disjoint two-CPU affinity masks, two encode threads per rank. Actual broadcast of temporary directory and selected count, all-gather of per-rank document lengths, concurrent shard writes to disjoint merged offsets, and both production barriers. Diagnostic V4096, fresh train-only fit on rank 0 and reload on rank 1. Reduced-step deterministic selection deliberately bypasses timed corpus calibration. Two seeds x 72 train sessions x four paired blocks, arm order alternating and reversed by seed. 36 sessions per rank per call, so this is not a stress test of multi-batch rank shards.

Each rank independently runs the serial list encoder per source session, including original BOS/EOS flags, before timing. On every call both ranks verify the full merged token digest, every start/end offset, selected document indices, and shared output path. Additional synchronization for timing/verification is outside the function timing. Measure each rank from function entry to return, then take the larger rank duration; report median of paired ratios and arm medians separately. Timed scope includes source decode, ordered encoding, shard write/merge, in-function collectives, remapping; excludes fixture preparation, fit, oracle, process group startup, cleanup, pretagging, GPU training and judge. Unlike deployment: Gloo rather than NCCL and two local ranks rather than eight GPUs. No BPB or step-rate claim.

Reproduce from outside exports: prepare the two source exports following sibling `sr42-batch-buffer/README.md`; with `d` the absolute directory here, run:

```sh
scratch=$(mktemp -d /tmp/sr42-gloo-XXXXXX)
sh "$d/run.sh" "$ref" "$alt/train.py" /data "$scratch"
```

Scratch holds the newly fitted train-only tokenizer and diagnostic results, never submission content. The recipe patch does not change calibration, pretagging or scoring. No new optimizer-equivalence claim.

All 16 distributed calls passed the serial oracle on both ranks.

| Seed | Output tokens | Median max-rank wall, owner / native (s) | Paired speedup | Faster pairs |
|---:|---:|---:|---:|---:|
| 56 | 4,031,463 | 6.897 / 4.656 | 1.492× | 4/4 |
| 57 | 4,286,350 | 7.409 / 6.306 | 1.192× | 4/4 |

Default torchrun rendezvous was stopped before measurement because the host name could not resolve. Reported results use a local file rendezvous and Gloo loopback; no changes to the tested retokenizer.

Decision: keep as a candidate for a later independent production setup ablation. Distributed coordination did not erase the speedup in this two-rank CPU screen. No basis for extrapolating the ratio to whole-run wall or hidden BPB.
