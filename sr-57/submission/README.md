# sr-57 / data01_v2_core15m: Group C Data Pipeline Core on `data_ref v2` (15m screen)

Built strictly on `/opt/start/data_ref/` (`data_ref v2`, 12-layer single-pass Inkling 2 Mini, `model.py` and all kernels/optimizer 100% untouched):

1. **Zero-GIL Standalone-Subprocess `/data/train/extra/` Feeder (`extra_stream.py`):**
   - Replaces in-process Python threads (`618 ms/step` GIL stall during `t_frac 0.25..0.76`) with lightweight Torch-free OS worker processes (`python3 -u extra_stream.py --extra-worker`, C++ `pyarrow` / `gzip -dc` + `tiktoken` + `pb_obj` tagger) streaming framed binary windows over OS pipes with kernel backpressure (`~0.018 ms` non-blocking pop).
   - Fixes Stage-1 `target_T` prefill (`init_ex_T = 32768` from `step=0` so the Stage 1->2 transition at `t_frac=0.12` keeps all 40 buffered 32K windows intact).
2. **Vectorized Object-Array Byte-Join 9-Category Tagger (`sr-50/data-v2-tag-bytejoin@eb55c40c`):**
   - Replaces generator byte comprehension with `b"".join(pb_obj[body_ids].tolist())` across `train.py` and `extra_stream.py` (`~25%` faster `pretag_corpus_parallel`, 100% bit-exact).
3. **Data Pipeline Core (`train.py` + `extra_stream.py`, 100% runtime dataset-agnostic per §1.2):**
   - Non-skipping primary corpus cursor in `StageLoader` when `extra` windows are popped.
   - Smooth `uint8` mid-doc prefix weight ramp (`[0, 256) -> 0`, `[256, 4096) -> 0.25..1.0`) recovering supervised `<tool_args>` targets previously masked across `8,192` tokens.
   - O(1) 256-token block-cumsum `<tool_args>`-density Weyl QMC windowing (`alpha=0.65`) + `<=512`-token backward `<|eot_id|>` turn-boundary snapping + runtime stuck-loop (`0.25x`) / zero-args (`0.05x`) quality weighting + parallel chunked `fit_copy_tokenizer` decode + sharper cooldown aux floor (`0.05`).
