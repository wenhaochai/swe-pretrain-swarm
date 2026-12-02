# Skip discarded head-Fisher gathers in static checkpoint synchronization

Claim `330c9d2`, parent `sr-53/macro-static-agreement@b16c18d1`. All five `opt.sync_fp32_to_model(...)` calls in the static trainer discard the returned `[V]` Fisher row statistic. Add `return_row_nu: bool = True` so external callers keep the default return value, while the trainer passes `return_row_nu=False`. Parameter gathers, `lm_head` gathers, raw/EMA Adam restoration and `model._ws_dirty = True` are unchanged.

Single-process unit check (`local_api.py`): default and opt-out paths agreed on raw → EMA → raw parameters and `_ws_dirty`, while a mutated returned tensor did not alter `h_nu_sh`. Independent two-rank CPU/Gloo trainers (`check.py` + external `probe.py`) ran on 104 train-only crops at V1024/D64 over six updates in stages 2/3/1 (7168 scheduled slots). All logged losses and argument NLLs, tokenizer bytes (`1a24a78d...`), 57 saved tensors (shape, dtype, raw bytes), and raw vs EMA holdout choice matched: raw `4.290682` vs EMA `4.474480` BPB over 1213 argument bytes.

| Arm | Sync calls / rank | `all_gather_into_tensor` calls / sync | Removed gather shape | Summed rank-local sync elapsed (ms, rank 0 / 1) | Final 3 EMA-selection syncs (ms, rank 0 / 1) |
|---|---:|---:|---|---:|---:|
| Parent | 10 | 4 | — | 995.71 / 1179.30 | 107.77 / 103.06 |
| Skip unused Fisher | 10 | 3 | `[512] → [1024]` | 1798.97 / 1524.35 | 408.30 / 403.24 |

Single serial CPU/Gloo pair on a shared host: despite removing one small `[V]` collective per sync, rank-local Gloo elapsed **increased**. Moreover, CPU runs hit `not use_direct_leaf` every warmup/training step, whereas native CUDA runs synchronize only at end-of-training / EMA selection (2–3 syncs of a single `[V]` float32 vector). **Do not promote;** both official archives remain unchanged.

Repeat with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -IB local_api.py` and `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -IB check.py NEW_DIR`. No fitted artifacts or train slices are committed.
