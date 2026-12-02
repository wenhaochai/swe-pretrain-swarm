# sr-13 / exp06 — Unlooped 18L x 1p `Inkling2MoE` (`521.20M` Total / `308.86M` Active, 1-Hour Budget)

- **Group / Tier**: `[A][60m]` (`budget.json = {"test_time_adaptation": false}`, bounded to `<= 3,480 s` train wall + `~40 s` 8-GPU 32K stateless scoring `<= 3,600 s`).
- **Builds-on**:
  - Trunk: `/opt/start/arch/inkling_2_mini/` (`Inkling 2 Mini` 1-pass unlooped `loop_num_passes=1`, `5:1` sliding-1024:full-32K `[5, 11, 17]`, K/V causal 4-tap short conv, input-conditioned relative-lag bias, Block AttnRes `n_layers_per_attn_res_block=3`).
  - MoE FFN & Optimizer: `sr-13/exp05-a-inkling-moe` (Sigmoid-`SqrtGate` `1.000x` `MuonH` variance lock, Krajewski `(K/E)^0.30` routed-expert LR scaling, Borkar `1.25/sqrt(D)` router LR, Loss-Free Router Bias Load Balancing frozen at `swa_start=0.80`).
  - Group-D Hopper SM90 Kernel Stack: `inkling_split_band_attn.py` (exact near `<1024` Triton `rel_bias` + runtime-parity-gated Hopper FA3 / `aten` FA2 far `>=1024` LSE merge), `inkling_attn_fused.py` (`BM=32` bwd), `inkling_attnres.py` (`-27%` HBM), `inkling_sconv.py` + `inkling_static_sconv.py` (`doc_start` 4-tap conv), `cuda_kernels.py` (`FusedDenseBF16CE` `0 B` `[chunk, V]` scratch).
  - Pure-Static Recipe & Runtime `extra/` Discovery (`README.md §1.2` compliant): `IsoHomoCopyTikTok` (`V=32,768`), `<eos>`-isolated `Smear`, `DualSurface` + `ToolCallMTPAdapter`, progressive `16Kx16 -> 32Kx8 -> 32Kx8x2`, runtime `extra/` pool (`extra_end_frac=0.78`), `PEMA` + `Sphere-SWA` + unseen-repo `tau` fold + `fold_surface_rows()`.
- **Architecture (`--moe_enable 1`, default; `--moe_enable 0` runs matched `308.74M` Dense `18L x 1p` control)**:
  - `D=1024, H=16, KV=4, hd=64, layers=18, loop_num_passes=1, n_layers_per_attn_res_block=3` (`6` depth blocks).
  - `first_k_dense=3` (`[0, 1, 2]` Dense `SoftcappedSwiGLU(1024, 2752)`), layers `3..17` (`15` MoE layers): `Shared SoftcappedSwiGLU(1024, 1536)` + `Top-2` of `E=8` `Routed SoftcappedSwiGLU(1024, 768)`.
  - Parameters: `521.20M` physical (`412.69M` non-embed) / **`308.86M` active (`200.34M` active non-embed)** == **`1.0004x`** active FLOPs/params of Dense `18L x 1024D x 1p` (`308.74M` / `200.22M`).
