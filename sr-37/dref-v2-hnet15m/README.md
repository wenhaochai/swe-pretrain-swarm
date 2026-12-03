# sr-37 / dref-v2-hnet15m: Pure 1-Byte Cartesia-26 H-Net on Frozen `data_ref_v2` (15m Screen)

15-minute screen (`budget.json = {"seconds": 900, "test_time_adaptation": false}`, `target_train_wall=790.0s`) wrapping **Pure 1-Byte Cartesia-26 Dynamic Chunking (`V=320`, `R=4.5`, `B=32, T=32768`)** around the **untouched `12L x 1024D` single-pass Inkling 2 Mini trunk** (`/opt/start/data_ref`), paired against `sr-37/dref-v2-ctrl15m` (`job 8`).

## Orthogonal Design (`sr-36..38` H-Net Track)
- **Frozen Inner Trunk**: Untouched `12L x 1024D` `Inkling2Mini` (`I=3072, H=16, KV=4, head_dim=64, loop_num_passes=1, full_attn_offset=3, d_rel=16, rel_extent=1024`, K/V short conv, Block AttnRes, softcapped SwiGLU, `inkling_attn_fused` + `inkling_attnres_v2`).
- **Outer Byte Stack (`hnet_bytes.py`)**: `D_outer=512, I_outer=1536`, `enc=2, dec=2` hybrid outer blocks (`ByteScanBlock` fused Triton causal affine scan + `ByteSlideAttnBlock` `W=256` asymmetric sliding attention), `cartesia26` calibrated predictive+cosine EOC router (`W_q=W_k=I`, step-0 `erfinv`-calibrated `W_pred` bias hitting `1/R` at step 0), `<eos>`-isolated Mean+End chunk pooling, causal chunk-EMA dechunker + STE confidence modulation.
- **Bit-Exact Zero-GIL Setup & Streaming**: Out-of-process `--es-worker` `extra_stream.py` (`_pad_tail_64`, SplitMix64 rank-sync `should_use_extra`), threaded `extract_byte_corpus_parallel`, 64KB/256KB L1-bloom prefilter, and zero-torch `--pretag-worker` pool.
- **Verification**: Archive `211709c4ba1ca76cabb066abd8fe44a35835a2397c1d83058edeeea2ab67e42e` (`0.13 MiB`, `0` `__pycache__`), `preflight.py` 9/9 + live `nanotb.score.run(..., causal=True)` PASS (`causal.ok=True`, `max_diff=1.91e-6`, `grad_modes=0.0`).
