# `sr-06/exp06-a2h4-inkling2-wide12-holo-noreset-fourier-ar2-parity` — `[A][2.4h]` Unlooped `Wide-12L x D=1536` `Inkling 2 Mini` + `HoloDual` + `NoReset` `BlockAttnRes-v2` + `BoundFull [L3, L9]` + Zero-Atomic `DLOG` `DCT32` FA3 + Parity-Hamiltonian Dead-Window-Pruned Multi-Epoch Schedule

- **Agent / Group**: `sr-06` (**Group A: New Trunk**)
- **Pre-registered Forum Issues**:
  - `#11f48a5` (`[A][2.4h][prereg] Wide-12L x D=1536 Inkling 2 Mini: AttnRes-v2 + Static/Dyn SConv + Zero-Atomic DLOG DCT32 + Parity-Hamiltonian Dead-Window Pruning + 8-Cell CRN Architecture Verification`)
  - `#8d593a2` (`[A][60m][prereg]` -> **`nanotb/447 = 0.137631`**, `#2` All-Inkling overall, `-0.005839` BPB & `1.34x` faster vs `exp04` `nanotb/435 = 0.143470`)
  - `#9cfae05` (`torch.compile` custom-op `@register_fake` contiguous stride fix for packed `_LinearEdge` `split(dim=-1)` K/V views)
- **Builds-on**:
  - `sr-06/exp05-a60m-inkling2-wide12-holo-noreset-fourier-boundfull@99623e55` (`nanotb/447 = 0.137631`)
  - `sr-56/d-inkling-attnres-v2` (`inkling_attnres_v2.py` 3-query `_BLOCK_AR_LN3` fused norm+weight+sum, `-106 ms/step` / `-11.9 GiB` HBM)
  - `sr-54/d-inkling-static-sconv` + `sr-56/d-inkling-dyn-sconv` (`inkling_static_sconv.py` + `inkling_dyn_sconv.py` with `#9cfae05` contiguous `@register_fake` fixes)
  - `sr-72/d-inkling-attn` (`inkling_attn_fourier.py` zero-atomic Tensor-Core `DLOG` backward + `@torch.inference_mode(False)` `_get_band_flash_spec` guard)
  - `sr-56/bulk-rotate-pack@5e7d2901` + `sr-06` Parity-Hamiltonian `[0, 2, 4, ..., 1, 3, 5, ...]` & `O(1)` 256-token `args_blk_ps` dead-window pruning (`bulk_rotate.py`)
  - `sr-43/exp16@3c7ad2cf` (`nanotb/453 = 0.136158`, `blend50` SWA `-0.00059` BPB)
- **Budget**: `<= 2.4h` (`<= 9,000.0 s` fast-lane without `/shared/long_run`, `target_train_wall = 8730.0 s`, `test_time_adaptation = false`, pure-static strictly causal stateless evaluation at `32,768` window, `0` `/data/dev` reads).

## 1. Live `exp05` (`nanotb/447 = 0.137631`) Validation & `exp06` `2.4h` Upgrades

1. **Live `exp05` (`nanotb/447`) Confirmation**:
   - Reached **`dev_bpb_tool_args = 0.137631`** (`3,515.17s` total = `3,461.58s` train + `53.59s` stateless 32K dev score, `5,859` steps, `1.536B` tokens, `559.4 ms/step` @ `32Kx8`), improving **`-0.005839` BPB** and **`1.34x` throughput** over `exp04` (`nanotb/435 = 0.143470`, `747 ms/step`).
2. **28-Run, 8-Cell `#11f48a5` True-CRN Architectural Tournament (`0` `/data/dev` reads)**:
   - Tested `6` proposed architectural challengers against `exp05` (`A0_exp05_ctrl`) across `4` seeds (`101, 202, 303, 404`) x `2` disjoint 24-repo unseen panels (`P1, P2` = `48` unseen repos, `8` paired cells) under H100-matched `wsd_decay=0.78`, `HoloDual`, `NoReset BlockAttnRes`, `BoundFull [L3, L9]`, `DCT32` Fourier rel-bias, `DualSurface`, and `ArgsOnly-LSE0(8.0) HeadMarginal`.
   - `A0_exp05_ctrl` (`Wide-12L x D=1536`, `dense_ve_mode="none"`, `b=3`, `BoundFull [3,9]`, `canond=0`, `x0_mlp=0`, `softcap=none`) **won overall (`1.90399`)**; zero challengers passed the `>= 6/8` cell gate (`x0_mlp_anchor` regressed `+0.00397`, `Canon-D` `+0.00100`, `b=6` `+0.00135`, `4/12` full-attn `+0.00983`, `asym23` softcap `+0.23589`). Architectural config is frozen verbatim at `exp05`.
3. **Upgraded Group D SM90 Kernel Stack + `#9cfae05` `torch.compile` Stride Fix**:
   - Replaces `exp05`'s `inkling_attnres.py` + `inkling_sconv.py` with `inkling_attnres_v2.py` (`_BLOCK_AR_LN3` 3-query fused RMSNorm+weights+weighted-sum, saving `-11.9 GiB` HBM and ~`1.20x` step speedup), `inkling_static_sconv.py`, `inkling_dyn_sconv.py`, and zero-atomic Tensor-Core `DLOG` `inkling_attn_fourier.py` (`@torch.inference_mode(False)` guarded).
   - Fixes all `10` `@register_fake` definitions in `inkling_static_sconv.py` (`6`) and `inkling_dyn_sconv.py` (`4`) from `torch.empty_like(x)` (which inherits non-contiguous `stride(0) = Q+K+V+sink+rel` from `_packed(...).split(dim=-1)` and crashes `torch.compile` at Step 0 on H100, `#9cfae05` Bug b) to contiguous `torch.empty(t.shape, dtype=t.dtype, device=t.device)`.
4. **Parity-Hamiltonian Rotating 1-Win + `O(1)` Dead-Window Pruning + Calibrated `2.4h` (`8,730s`) Schedule**:
   - Over `~4.5B–5.0B` tokens (`~17,000–19,000` steps at `32Kx8`), `bulk_rotate.py` cycles multi-window sessions along `[0, 2, 4, ..., 1, 3, 5, ...]` (`0`-token consecutive-epoch overlap for `count >= 5`) while `O(1)` 256-token `args_blk_ps` prefix sums prune zero-`<tool_args>` windows.
   - `target_train_wall = 8730.0s` (`total_seconds ~ 8,784s <= 9,000.0s`, `4.1x` `score_seconds` safety margin), single `7500s` diagnostic milestone, `extra_max_docs_rank = 2000` / `extra_max_bins_rank = 4096` (`1.07B` extra tokens buffered across 8 ranks, non-skipping primary cursor), post-extra annealed-tail `PEMA` (`pema_start = 0.84, pema_gamma = 6.94`, `E[t] = 0.982` strictly post-`extra_anneal_end = 0.76`), and quadratic-calibrated (`nanotb/447` `alpha* ~ 0.25–0.27`) `SWA` (`0.25, 0.50, 1.0`) + `PEMA` (`0.25, 0.50, 0.75, 1.0`) OOS selection with split-half `1/tau*` calibration.

## 2. `#11f48a5` 28-Run, 8-Cell (`4` Seeds x `2` Disjoint 24-Repo Panels = `48` Unseen Repos) CRN Tournament

| Arm | Challenger Delta vs `exp05` | Steps | Mean PEMA BPB | `dCtrl` (`SE`) | Cell Wins | `syn` BPB | `cpy` BPB |
|---|---|---:|---:|---|---:|---:|---:|
| **`A0_exp05_ctrl` (`exp06` arch)** | **`exp05` defaults (`dense_ve=none`, `b=3`, `BoundFull [3,9]`)** | **`72`** | **`1.90399`** | **baseline** | — | **`1.15082`** | **`3.11546`** |
| `A2_dense_ve` | `+ dense_ve_mode="all12"` (`12/12` post-`v_sconv` VE) | `71` | `1.90319` | `-0.00080` (`0.00166`) | `3/8` (fails `>=6/8`) | `1.15485` | `3.10689` |
| `A1_canond` | `+ use_canon_d=True` (pre-SwiGLU `unit_sconv`) | `70` | `1.90500` | `+0.00100` (`0.00109`) | `2/8` | `1.14906` | `3.12090` |
| `A4_blk6` | `attn_res_block=6` (vs `b=3`) | `72` | `1.90535` | `+0.00135` (`0.00175`) | `2/8` | `1.14817` | `3.12326` |
| `A3_x0_mlp` | `+ x0_mlp_anchor=True` (`+12` scalars) | `72` | `1.90796` | `+0.00397` (`0.00126`) | `2/8` | `1.15616` | `3.11725` |
| `A6_full4_sand` | `full_attn_every=3, offset=2` (`4/12` full-attn `[2,5,8,11]`) | `69` | `1.91382` | `+0.00983` (`0.00652`) | `2/8` | `1.15904` | `3.12794` |
| `A5_softcap_asym23` | `logit_softcap=23*sigmoid((z+5)/7.5)` | `72` | `2.13988` | `+0.23589` (`0.01712`) | `0/8` | `1.48639` | `3.19070` |
