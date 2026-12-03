# Group B Data-v3 + GIL-Free Extra Streaming on Fixed `data_ref_v2` (`12L x 1024D` Inkling 2 Mini)

Fixed trunk/optimizer/kernels: all 11 trunk Python files (`cuda_kernels.py`, `eval_utils.py`, `inkling_attn_fused.py`, `inkling_attnres_v2.py`, `inkling_ckpt.py`, `inkling_sconv.py`, `inkling_static_sconv.py`, `lexical.py`, `model.py`, `optim_zero1.py`, `source_bytes.py`) are 100% byte-for-byte SHA-256 identical to `/opt/start/data_ref/` (`data_ref_v2`: single-pass `12L x 1024D` `Inkling 2 Mini`, `loop_num_passes=1`, full attention at `L3, L9`).

Only `train.py` and `extra_stream.py` are modified:
- Throughput & `cu_seqlens` fixes for `/data/train/extra` (`DATA_TRACK.md` callout):
  1. Fixes `_pad_tail_2048` in `extra_stream.py` (`ids[pos:T] = eos_id` previously created up to ~20,000 1-token `<eos>` varlen segments per padded window) to match `train.py`'s 2048-strided `<eos>` padding over `<bos>`.
  2. Moves all gzip decompression, JSON parsing, BPE encoding, and 9-category tagging out of the training process into GIL-free `CUDA_VISIBLE_DEVICES=""` OS worker subprocesses (`--extra_mp 1`), pre-warming native Stage-2 `32K` windows during Stage 1 with kernel pipe backpressure.
- 3-Seed CRN Verified `Data-v3` Recipe (`-0.2840` mean BPB on unseen `/data/train` repos, `3/3` seed wins):
  - Lever A: Zero-skip primary `StageLoader` cursor, `ArgDense(k=3)` multi-window density selection, and `uint8` smooth prefix loss ramp (`0.25 -> 1.0` over `0.125 * T`) replacing hard `ctx_warmup` masking.
  - Lever B: Dataset-agnostic arg-key schema twin discovery across `<data>/train/extra/` (no hardcoded subset, tool, or language names), runtime alias normalization, stuck-loop filtering, language balancing, and expanded system-body macro discovery (`sys_bodies_cap=12`).
  - Lever C: Exact vectorized 4-gram `ToolArgsTokenTagger` (`ngram=4`) and synthesis/source annealing schedule (`w_args_synth=1.50, w_args_copy=0.85, anneal_start=0.45`), annealing `p_extra -> 0.0` at `t_frac=0.76` before `Power-EMA` (`0.77`) and `SWA` (`0.80`).

All training, tokenizer fitting, and extra-subset discovery derive strictly from `<data>/train` inside the timed run (`test_time_adaptation: false`, pure-static model).
