# ConceptHNetOuter Full-D (`R=2.0`, `IntraPrefix=0.25`) + Data Track v2 (`b08`)

Pure static causal language model wrapping the frozen `12L x 1024D` single-pass Inkling 2 Mini trunk (`228.2M` trunk params) with a document-isolated, strictly causal `ConceptHNetOuter` (`Full-D=1024`, `d_route=256`, target chunk compression `R=2.0`, `dec_intra_scale=0.25`, `24.16M` outer params, `252.4M` total params).

## Architecture (`hnet_ops.py`, `model.py`)
1. **Outer Causal Encoder**: 4-band multi-timescale causal EMA scan (`gamma in {0.50, 0.80, 0.93, 0.98}`) + short causal depthwise conv (`k=4`) + gated `D=1024` residual block, strictly reset at document boundaries (`<eos>` / `cu_seqlens`).
2. **Strictly Causal EOC Salience Router + Deterministic Segment Pooling**: Adjacent normalized cosine dissimilarity + learned salience logit with STE ratio regularizer (`R_target=2.0`, `w_aux=0.03`). Chunk boundary forced at `doc_start` and `<eos>`; open segments pooled via parallel associative affine scan (`O(N)` Triton, `0` atomics, `0` cross-doc bleed).
3. **Frozen `12L x 1024D` Inkling 2 Mini Trunk**: Unmodified 12-layer trunk (`3:1` sliding/full GQA `16Q/4KV x 64d`, `AttnRes v2`, `SwiGLU 3072`) operates in concept-chunk space (`~M = N / 2` chunks, static `M_pad = 20,480` at `N = 32,768`, `compile_blocks()` `dynamic=False` for 0 post-warmup recompiles).
4. **Confidence-Weighted Causal EMA Dechunker + `IntraPrefix` Partition + Outer Decoder**: Causal chunk-space EMA smoothing + skip residual from encoder + open-chunk `IntraPrefix` causal prefix summary (`dec_intra_scale=0.25`) + boundary indicator + multi-timescale causal EMA + `SwiGLU 3072` token decoder.
5. **Eval / Scorer Invariance**: In eval mode (`not self.training`), `M_pad` depends solely on `N` and `chunk_cu_pad[-1] = M_pad` absorbs trailing zero-padded slots into the final segment (`0.0` `causal_max_diff`, `0.0` 4-mode scorer diff).

## Data & Runtime (`train.py`, `extra_stream.py`)
- Trained from scratch on `/data/train` + `/data/train/extra/` (`test_time_adaptation: false`, zero dev reads, zero hardcoding).
- Overlapped `AsyncTokenizerFitter` (`4200` docs) + Zero-GIL `/dev/shm` `ExtraWindowStream` (`K=8` Best-Fit Open Bins) + `<tool_args>`-positive `S=T//2` windowing + `holdout_docs=48` (`<=45%` singleton cap) + `horizon_wide64=1`.
- Pre-`import torch` per-rank JIT/Triton/Inductor cache directory (`0o755`) in both `train.py` and `model.py` (`RECENT_FAILURES N0`).
