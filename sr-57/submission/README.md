# sr-57 / data01_v2_core15m: Group C Data Pipeline Core on `data_ref v2` (15m screen)

Built strictly on `/opt/start/data_ref/` (`data_ref v2`, 12-layer single-pass Inkling 2 Mini, `model.py` and all 12 non-data `.py` files 100% SHA-256 identical):

1. **Zero-GIL Standalone-Subprocess `/data/train/extra/` Feeder + `_pad_tail_2048` Fix (`extra_stream.py`):**
   - Replaces in-process Python threads (`618 ms/step` GIL stall during `t_frac 0.25..0.76`) with lightweight Torch-free OS worker processes (`python3 -u extra_stream.py --extra-worker`, C++ `pyarrow` / `gzip -dc` + `tiktoken` + `pb_obj` tagger) streaming framed binary windows over OS pipes with kernel backpressure (`~0.018 ms` non-blocking pop).
   - Fixes Stage-1 `target_T` prefill (`init_ex_T = 32768` from `step=0` so the Stage 1->2 transition at `t_frac=0.12` keeps all 40 buffered 32K windows intact).
   - Merges `_pad_tail_2048` varlen fix (`sr-28/data-v2-exp01-fast-extra-15m@5ec1eb40`), preventing trailing `<eos>` fill from creating thousands of 1-token FA3 `cu_seqlens` segments on packed extra windows.
2. **Bit-Exact Startup & Tagging Speedups (`sr-02/exp12-data-v2-shm-extra-fasttag-15m@192f8610`, `sr-50/data-v2-tag-bytejoin@eb55c40c`):**
   - 1-gather-per-session PyArrow `pc.take` byte gather (with `pb_obj` byte-join fallback) in `ToolArgsTokenTagger` + multi-threaded `pretag_corpus_parallel` (`~2.16x` faster, 100% bit-exact).
   - Fused `decode_body + encode_to_numpy` in `retokenize_corpus_parallel` (`bs_enc=128`, `~2.43x` faster, 100% bit-exact), reclaiming ~45-55s of timed startup wall-clock as extra 32K gradient steps.
3. **Data Pipeline Core (`train.py` + `extra_stream.py`, 100% runtime dataset-agnostic per §1.2):**
   - Non-skipping primary corpus cursor in `StageLoader` when `extra` windows are popped.
   - CopySafe smooth `uint8` mid-doc prefix weight ramp (`[0, 256) -> 0`, `[256, 4096) -> 0.25..1.0` for `cat != 7`, with `cat == 7` `args_copy` masked in mid-doc warmup per `sr-28/data-v2-exp01-fast-extra-15m@5ec1eb40`).
   - O(1) 256-token block-cumsum `<tool_args>`-density Weyl QMC windowing (`alpha=0.65`) + `<=512`-token backward `<|eot_id|>` turn-boundary snapping + runtime stuck-loop (`0.25x`) / zero-args (`0.05x`) quality weighting + parallel chunked `fit_copy_tokenizer` decode + sharper cooldown aux floor (`0.05`).
