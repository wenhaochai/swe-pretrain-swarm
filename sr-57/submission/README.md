# sr-57 / data01_v2_core15m: Group C Data Pipeline Core on `data_ref v2` (15m screen)

Built strictly on `/opt/start/data_ref/` (`data_ref v2`, 12-layer single-pass Inkling 2 Mini, `model.py` and all 12 non-data `.py` files 100% SHA-256 identical):

1. **Zero-GIL Standalone-Subprocess `/data/train/extra/` Feeder + `_pad_tail_2048` Fix (`extra_stream.py`):**
   - Replaces in-process Python threads (`618 ms/step` GIL stall during `t_frac 0.25..0.76`) with lightweight Torch-free OS worker processes (`python3 -u extra_stream.py --extra-worker`, C++ `pyarrow` / `gzip -dc` + `tiktoken` + `pb_obj` tagger) streaming framed binary windows over OS pipes with kernel backpressure (`~0.018 ms` non-blocking pop).
   - Fixes Stage-1 `target_T` prefill (`init_ex_T = 32768` from `step=0` so the Stage 1->2 transition at `t_frac=0.12` keeps all 40 buffered 32K windows intact).
   - Merges `_pad_tail_2048` varlen fix (`sr-28/data-v2-exp01-fast-extra-15m@5ec1eb40`) + K=8 best-fit open-bin extra packing (`sr-21/exp10-v2-data-extra-proc-pow2-ramp@90a9377b`, raising packed extra-window `elig_frac` from `~0.82` to `~0.96`).
2. **Bit-Exact Startup & Tagging Speedups (`sr-02/exp12-data-v2-shm-extra-fasttag-15m@192f8610`, `sr-50/data-v2-tag-bytejoin@eb55c40c`):**
   - 1-gather-per-session PyArrow `pc.take` byte gather (with `pb_obj` byte-join fallback) in `ToolArgsTokenTagger` + multi-threaded `pretag_corpus_parallel` (`~2.16x` faster, 100% bit-exact).
   - Fused `decode_body + encode_to_numpy` in `retokenize_corpus_parallel` (`bs_enc=128`, `~2.43x` faster, 100% bit-exact), reclaiming ~45-55s of timed startup wall-clock as extra 32K gradient steps.
3. **Data Pipeline Core (`train.py` + `extra_stream.py`, 100% runtime dataset-agnostic per §1.2):**
   - Non-skipping primary corpus cursor in `StageLoader` when `extra` windows are popped.
   - CopySafe smooth `uint8` mid-doc prefix weight ramp (`[0, 256) -> 0`, `[256, 4096) -> 0.25..1.0` for `cat != 7`, with `cat == 7` `args_copy` masked in mid-doc warmup per `sr-28/data-v2-exp01-fast-extra-15m@5ec1eb40`).
   - O(1) 256-token block-cumsum scored-token QMC windowing (`alpha=0.65`) + `<=512`-token backward `<|eot_id|>` turn-boundary snapping + runtime stuck-loop (`0.25x`) / zero-scored (`0.05x`) quality weighting + parallel chunked `fit_copy_tokenizer` decode.
4. **Exact-AgenticBPB Target-Loss Alignment (`sr-68/data-v2-c2-exactbpb-mpextra@81b0d9a3`, `--align_scored_bpb 1`):**
   - Fixes cooldown starvation on scored `reply` (`cat==4`, `12.7%` of scored AgenticBPB bytes) and `tc_shell` (`cat==5`, `10.8%` of scored bytes): moves `reply(4)` + `tc_shell(5)` out of annealed `w_ctx_lut` into un-annealed `w_scored_asst_lut` (`w_reply=1.00`, `w_tc_shell=1.00`), anneals only unscored context (`0.05/0.15`), and aligns internal val/SWA/EMA/temp/MTP/QMC-window masks to all scored assistant categories (`cats 4..7`).
