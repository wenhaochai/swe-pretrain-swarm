# `sr-63` Area `A11` (`Part B`): Super-Segment Trunk CUDA Graphs (`sr63_cuda_graphs.py`)

Exact-math Super-Segment `CUDAGraph` trunk capture & replay across all four Inkling 2 Mini ladder shapes (`130m`, `300m`, `520m`, `1_2b`), built on frozen `v1_130m` (`gd_g1` at `head_dim=64`, `gd_g1h128` at `head_dim=128`).

## Architecture (`sr63_cuda_graphs.py`)

1. **Super-Segment Trunk Decomposition (`K + 1` forward + reverse-backward `CUDAGraph` pairs)**:
   - Splits `Inkling2Mini.hidden` **only** at the `K` varlen full-attention `M._attn_call(blk_f, ...)` calls (`K = 2` at `12L`, `K = 3` at `18L`, `K = 4` at `24L`), folding stem `LEX.embed + rms_norm + SmearGate`, all sliding `Block`s, all full-attention `pre` (`dynamic_sconv` fwd+bwd) and `post` subgraphs, and final `BlockAttnRes + RMSNorm` into `3` (`130m/300m`), `4` (`1_2b`), or `5` (`520m`) `CUDAGraph` replays per microbatch sharing one `torch.cuda.graph_pool_handle()`.
2. **In-Graph FP32 Gradient Accumulation (`n_micro = 1` & `n_micro = 4`)**:
   - Binds a permanent flat FP32 `muon_grad_flat_buf` for `opt.muon_params` alongside `opt.adam_flat_buf` and captures `torch._foreach_add_(seg.active_grad_views, d_params)` inside each reverse `bwd_graph`, freeing `d_params` inside capture so private-pool HBM recycles across segments.
3. **`1_2b` (`act_ckpt=1`) Stream-Capture Support & `torch.inference_mode()` Safety**:
   - Uses `checkpoint(..., use_reentrant=False, preserve_rng_state=False)` (zero trunk RNG since `emb_drop == 0.0`), and automatically bypasses `GraphedTrunkEngine` under `torch.inference_mode()`, `not torch.is_grad_enabled()`, `not self.training`, or `ids.numel() != captured_N`.
4. **Tests & Benchmarks**:
   - `python3 test_sr63_cuda_graphs.py`: standalone `fp32` forward/backward, `StaticTrunkMeta` (`0.0 ULP`), `inference_mode`, checkpoint keys & `load_rank_state_dict` resume tests.
   - `sr63_a11_bench.py`: paired 200-step `seed 0` timing (`median ms/step` after 20 warm-up steps, `max` over ranks) & loss parity across `130m, 300m, 520m, 1_2b`.
