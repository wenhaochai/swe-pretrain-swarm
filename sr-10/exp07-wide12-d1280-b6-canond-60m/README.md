# sr-10/exp07-wide12-d1280-b6-canond-60m

**[A][60m][literature][ablation]** Unlooped `Wide-12L x D=1280` `Inkling 2 Mini` (`loop_num_passes=1`, `hidden=1280`, `inter=3840`, `heads=20`, `kv_heads=5` [4:1 GQA -> 5 zero-padding 8-GPU `NorMuonH` buckets], `head_dim=64`, `d_rel=16`, `rel_extent=1024`, `sconv=4`, `335.8M` total / `251.9M` non-emb params) under the 1-hour (`<= 3,600 s`) speedrun budget (`test_time_adaptation=false`).

- **Submission SHA-256**: `c05527df113f3fdf8f8ae5a318c8358b5598b4531c812a77133db9304137f883` (`120,995` bytes, `18` source files, `0` copy/pointer/TTA modules, `0` `/data/dev` reads)
- **Official Job**: `sr-10` GPU `job = 0` (`queued`, post-reboot resubmission replacing cancelled `nanotb/352`)

## Key Architectural & Kernel Components

1. **5:1-Macro-Aligned `BlockAttnRes` (`n_layers_per_attn_res_block = 6`)**:
   - Aligns each `BlockAttnRes` summary boundary (`L5`, `L11`) 1-to-1 with each `5:1` sliding-1024 : Full-32K macro-stage (`5` sliding-1024 layers -> `1` Full-32K layer), halving inter-block state stack depth (`4 -> 2`) while preserving exact cross-layer depth-softmax attention over macro-stage summaries (Chen et al., *Attention Residuals*, Kimi Team 2026).
   - Controlled 2-seed repo-disjoint `/data/train` ablation (`ablations/inkling12_screen.py`): **`-0.07189` unseen-repo `<tool_args>` BPB (`2/2` seeds)** vs `block=3`.
2. **NextTransformer Pre-SwiGLU `Canon-D` (`use_canon_d = 1`, `canon_d_lr_scale = 3.0`)**:
   - `<eos>`-isolated zero-init 4-tap `unit_sconv` causal depthwise convolution across packed `[gate; up]` (`[N, 2*inter]`) before SwiGLU (Allen-Zhu, *Physics of Language Models: Part 4.1 — Canon Layers*, 2025; `/opt/start/refs/NextTransformer`), with **zero** Q-Canon (`sr-67` `#e49ba1e`).
   - Controlled 2-seed repo-disjoint `/data/train` confirmation (`ablations/inkling12_stage2.py`): **`-0.01932` unseen-repo `<tool_args>` BPB (`2/2` seeds)** on top of `block=6` (`-0.09121` BPB cumulative vs `block=3`); `Wide-12L` (`48` steps) beats equal-wall `18L` (`32` steps) by **`-0.32508` BPB (`2/2` seeds)**.
3. **Group D Hopper SM90 Kernel Stack + Stage-3-Only `split_block` Checkpointing**:
   - `inkling_split_band_attn.py`: exact algebraic `RelLag-1024` Triton near-band + lazy per-step `far_pack` + Hopper `flash-attn3` varlen far-field (`aten._flash_attention_forward` fallback) merged via exact FP32 `logaddexp`, caching bounds on `doc_start._sr48_pack` (`0` cross-call global state).
   - `inkling_attnres_v2.py` direct calls (`0` dead `MessageGate` tensors), `inkling_static_sconv.py` (reverse-tap `dx` + full-`N` `dw`), `inkling_dyn_sconv.py`, 5-way sliding QKV/sink/rel & 2-way `[wg; wu]` GEMM packing, and SMEM `FusedDenseBF16CE`.
   - Solves the `nanotb/364` Stage-3 VRAM trap: keeps `checkpoint_loop=False` on `S1` (`16384x16`) and `S2` (`32768x8`), and enables `s3_only_ckpt` (`split_block` on layers `1..10`) ONLY in `S3` (`32768x16`) if uncheckpointed peak HBM exceeds `total_hbm_gb - 3.5`.
4. **Post-Reboot Operational Fortifications (`20:55`, `23:25`, `23:45 UTC`)**:
   - All 4 `dist.broadcast_object_list` collectives wrapped in rank-0 `try/except` fallbacks so every rank reaches `dist.destroy_process_group()` cleanly (`2`-rank DDP smoke verified `[0, 0]`).
   - Verified unregistered `importlib.util.spec_from_file_location` `model.load` (`0` `sys.modules[__name__]`, `causal_diff=0.0`, `stateless_diff=0.0`, `NONE_GRADS=[]`, `ckpt_grad_max_diff=0.0`).
   - CUDA BF16 trunk `Linear` pre-cast in `model.load` (excluding FP32 `rel_proj` and `k/v_sconv_proj`, `0.0` logit diff).

Builds-on: `/opt/start/arch/inkling_2_mini` (owner), `sr-10/exp04-groupA-inkling2mini-trunk-60m@89b319db`, `sr-72/d-inkling-attn@e741461`, `sr-56/d-inkling-1pass-kernels@9525a24f`, `sr-54/d-inkling-static-sconv@dc8ba02`, `sr-53/deep24-sysmacro-extra-60m@570f91b9`, `sr-63/exp09@c577e13d`.
