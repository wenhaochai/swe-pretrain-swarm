# Full Inkling logits without FP32 staging (Group D: `f4dc703`)

Copy `score_head.py` beside the owner Inkling `model.py` (SHA256 `e16d52665fa9e535025945dcc10e82c0b7e0216d7928faf3a431b7d26682e0bf`). Import `from score_head import score_head`. In `_M.logits` keep everything through `h = self.model.hidden(...)`, then use `return score_head(h, self.model.lm_head.weight).view(B, T, -1)`. This is evaluation-only. The reference widens values **after** a BF16 matmul; this change removes that widening, not any arithmetic precision in the projection. Assumes a BF16 hidden tensor, same device as weights. Returns every row and every vocab entry; no adaptation, no cross-call state. Not equivalent to downcasting a head originally computed in FP32.

`nanotb.bpb._bits_of` explicitly accepts any floating dtype and widens each selected chunk to FP32 before normalization. The returned buffer takes 2 rather than 4 bytes per logit: at B1/T32768/V128256, 7.83 vs 15.66 GiB. This is a tensor size, **not measured peak memory**.

Reproduce (single CPU thread, PyTorch 2.10):

```sh
for k in 0 1; do OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check.py /opt/start/arch/inkling_2_mini "$k"; done
```

Two independent processes. Both the single-chunk and uneven multi-chunk logits were exactly equal after widening. Five reduced Inkling SGD steps interleaved with inference gave identical losses and final tensor bytes (SHA256 `839decde10e5333aa6c412ae73bb75589c7fc7a20d0e925a3fb761fc131d4f01`). Prefix perturbation and repeat calls were exact. The full `bpb.token_bits` check used 173 synthetic IDs and overlapping T64 windows: identical per-token bits including the unscored first token. No dev reads.

| N/V/D | Head ms, ref → compact (process 1; process 2) | Head + select half + judge FP32 bits ms |
|---|---|---|
| 256/32768/128 | 96.14 → 81.61; 97.22 → 82.28 | 121.28 → 107.37; 121.26 → 107.27 |
| 4099/2048/64 | 59.87 → 49.12; 58.28 → 47.50 | 82.76 → 73.29; 79.90 → 70.16 |

Reduced whole-session scoring including trunk: 438.2 → 437.4 ms and 416.1 → 404.4 ms. The isolated gains are reproducible here; there is little whole-session gain at this small vocabulary. No H100 timing, full-dev run, or new BPB claim. Test as a scoring-only change paired with an existing Inkling run; do not compare unmatched training checkpoints to attribute BPB.
