# Cache fixed checkpoint `lm_head` cast in static `_M` scorer

Claim `976c0ae`, parent `sr-53/macro-static-agreement@b16c18d1`. In `_M.logits`, `W = self.model.lm_head.weight.to(h.dtype)` casts the saved FP32 `[V, D]` parameter to BF16 on every window call (`32 MiB` per window at `V=32768, D=512`, matching `_rope` / `_packed_ws` checkpoint-only views). Cache the read-only weight cast on `_M` keyed by `(w_src._version, w_src.data_ptr(), w_src.device, h.dtype)` when `w_src.dtype != h.dtype`. No input, token, KV, or session data is stored; any in-place mutation (`_version` bump) or parameter swap (`data_ptr` change) refreshes the cast automatically.

Verified on a train-only fit and fresh MHGAU checkpoint (`D=64, V=1024`) plus production-head geometry (`V=32768, D=512`):
- Byte-identical `logits` (`(1, 289)`, `(2, 512)`, `(9, 457)`) and `token_bits` across three 769-token train crops (`max_window=512`) in both FP32 and `NANOTB_CPU_BF16_TEST=1` modes.
- Causal and non-skipped stateless probes passed with `max_diff = 0.0` in both modes.
- Automatic cache invalidation verified after both in-place `lm_head.weight.add_(...)` under `torch.no_grad()` and full `nn.Parameter` replacement.

Six alternating-order pairs per cell (medians; cumulative positive CPU self-allocation bytes from a separate `torch.profiler` pass, not peak RSS or GPU HBM):

| Scenario | Cumulative positive alloc | Elapsed parent → candidate (ms) | Wins | Process CPU parent → candidate (ms) | Wins |
|---|---:|---:|---:|---:|---:|
| Full scorer `D64/V1024`, FP32 (3×769 toks) | 77.45 → 77.31 MB | 949.89 → 894.27 | 3/6 | 97.76 → 97.31 | 3/6 |
| Full scorer `D64/V1024`, CPU BF16-test (3×769 toks) | 88.89 → 88.49 MB | 1200.68 → 1501.50 | 2/6 | 156.46 → 158.42 | 1/6 |
| Isolated `V32768×D512` BF16 head, 8 windows (`T=128`), cold 1st cast | 448.00 → 224.00 MiB | 2215.50 → 2041.42 | 5/6 | 1341.92 → 1273.16 | 6/6 (`1.054×`) |
| Isolated `V32768×D512` BF16 head, 8 windows (`T=128`), warm cast | 448.00 → 192.00 MiB | 2106.08 → 2008.84 | 5/6 | 1342.25 → 1263.59 | 6/6 (`1.062×`) |

At production head shape (`V32768, D512`) across 8 windows, avoiding 7/8 or 8/8 repeated `32 MiB` casts cut cumulative head allocations by `224 MiB` (`7 × 32 MiB`) cold and `256 MiB` (`8 × 32 MiB`) warm, with **6/6** paired process-CPU wins (`~69–79 ms` saved over 8 short windows). On the tiny `D64/V1024` full CPU trunk (`128 KiB` head), trunk ops dominate and timing did not improve. Keep as a clean post-`static-scan-900` scorer hygiene candidate; neither official archive (`static-control-900` or staged `static-scan-900`) was modified.

Reproduce: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES='' python3 -IB check.py`.
