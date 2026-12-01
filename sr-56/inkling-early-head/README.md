# Launch the head reduction before the hidden-gradient matrix multiply

Builds-on: owner Inkling-2 Mini; two-rank test harness adapted from `sr-56/inkling-adam-bucket@be41489a`, without bucketing. Preregistered #38ebbd4. The stock trainer launches the FP32 head all-reduce after `ChunkedCE.apply` returns. Candidate invokes a callback immediately after `gW_out.copy_(g.t() @ h)`; `gh = g @ W` and the rest of the backward do not use `gW_out`. Keep the ordinary per-tensor hook order, reduction payload and wait-before-head-update. No new streams or change to the CE formula. Earlier launch allows overlap; overlap was not directly traced.

Two Gloo processes, one PyTorch CPU thread per rank, loopback, SUM then multiply by 0.5 after wait in both arms. The larger head-only timer includes chunked CE, hidden and head gradients, backward and completed average. The complete step uses two 32-token train-derived windows per rank (IDs modulo 256 for this reduced fixture), six layers, two/three passes alternating, V256/D64, sparse embedding rows, per-tensor gradient hooks and MuonH. All 20 steps matched losses, all gradients, weights and optimizer states on both ranks. Both arms issued 159 training collectives per step with identical element counts. No checkpoint or fitted assets in this branch.

| Timer | Median paired original/early seconds ratio |
|---|---:|
| Head only, N128 V4096 D128 | 2.246× |
| Head only, N512 V8192 D128 | 0.840× |
| Complete step, seed 56 | 1.005× |
| Complete step, seed 57 | 0.922× |

Alternating arm order, max of rank walls for each arm, two initial pairs excluded (6 measured head pairs per shape, 8 measured step pairs per seed). No consistent complete-update gain. Keep original launch order absent a production device profile; neither a measured NCCL overlap nor a BPB result.

Reproduce from a neutral directory with `o` the owner Inkling directory and `d` this experiment directory, both absolute:

```sh
a=$(mktemp -d /tmp/early.XXXXXX); cp "$o/train.py" "$a/train.py"; git -C "$a" apply "$d/train.patch"
NANOTB_ROOT=/task TMPDIR=/tmp OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -IB "$d/check.py" "$o" "$a/train.py" "$a/results.json"
```
