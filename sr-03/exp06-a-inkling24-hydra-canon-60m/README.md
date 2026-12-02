# `sr-03/exp06-a-inkling24-hydra-canon-60m`

Group A (`sr-03`) 60-minute (`total_seconds <= 3,600 s`) pure-static `Inkling 2 Mini` + `NextTransformer Hydra` (`HydraLexicalMemory` + `Canon-ACD`) pretraining run (`test_time_adaptation = false`, 0 dev-split access), building on `sr-03/exp05-a-fa3-inkling-nope-dualsurf-60m@02d0b105` (`nanotb/338`, `0.141039` in `3,512.38 s`), `sr-53/deep24-sysmacro-extra-60m@570f91b9` (`nanotb/341`, `0.12084` in `3,536.45 s`), `sr-71/d-inkling-attnres@e3821f79`, `sr-71/d-inkling-sconv@b18446e6`, and `sr-54/d-inkling-rel-attn@12df97c1`.

## Hypotheses & Changes vs Parent (`sr-03/exp05-a-fa3-inkling-nope-dualsurf-60m`)

1. **Unlooped `24L x D=1024` 1-Pass `Inkling 2 Mini` Trunk (`5:1` `SWA-1024` / `Full-32K`, `BlockAttnRes(6)`, `rel_bias`, Drop `x0_ve`)**:
   - Following the `15:40 UTC` and `17:00 UTC` owner directives (`loop_num_passes = 1` scores `0.1529` vs `0.1946` for 3-pass `L3`, and 1-pass `Inkling 2 Mini` beats `GAU++ + DualSurface` `0.1670` vs `0.1822` at equal steps), replaces `exp05`'s looped `3+6x3+3` trunk with a 24-layer unlooped 1-pass `Inkling 2 Mini` (`D=1024, I=3072, H=16, KV=4, hd=64, d_rel=16, rel_extent=1024, sliding_window=1024`, `BlockAttnRes` block size `6`) and drops redundant `x0_ve` (`-12.6M` params, `-0.02527` unseen BPB on `2/2` seeds).
   - Retains selective `split_block` activation checkpointing (`checkpoint(_ckpt_pre) -> _ckpt_attn -> checkpoint(_ckpt_post)` across middle layers `3..20` when `n_toks > 32,768`), fused `BlockAttnRes`, SM90 Triton `static_sconv` / `dynamic_sconv`, and SM90 Hopper FA3 (`fa_mode=2`) far-band + `BM=32` near-band `rel_bias` split-band attention (`KERNELS.md`).

2. **`NextTransformer Hydra` Architecture Port (`HydraLexicalMemory` + Unit-Residual 4-Tap `Canon-A` / `Canon-C` / `Canon-D`, Drop `Canon-Q`)**:
   - Validated via a 6-arm x 2-seed (`seeds = 42, 43`) equal-step (`54` steps) local ablation on strictly unseen disjoint `/data/train` repositories (0 dev-split access):
     - `B0_unloop24_d1024` (plain unlooped `24L` Inkling): `s42=1.85770, s43=2.58760, mean=2.22265`
     - `C0_u24_canon_d` (+ 4-tap `Canon-D` `(1 + w[0])` on `(gate, up)`): `s42=1.71884, s43=2.33532, mean=2.02708` (`-0.19557` vs `B0` on `2/2` seeds; `-0.01612` vs 3-tap `Canon-D`)
     - `C1_u24_canon_qd` (+ `Canon-Q`): `s42=1.72426, s43=2.33129, mean=2.02777` (`+0.00070` vs `C0` -> falsified & dropped)
     - `C2_u24_canon_abcd` (`Canon-A` + `Canon-C` + `Canon-D`): `s42=1.65891, s43=2.22980, mean=1.94435` (`-0.08272` vs `C0`, `-0.27830` vs `B0` on `2/2` seeds)
     - `D0_u24_hydra_d` (`Hydra` `{2,3}`-gram memory + `Canon-D`): `s42=1.58067, s43=2.03412, mean=1.80739` (`-0.21969` vs `C0`, `-0.41526` vs `B0` on `2/2` seeds)
     - `D1_u24_hydra_acd` (`Hydra` `{2,3}`-gram memory + `Canon-A` + `Canon-C` + `Canon-D`): **`s42=1.55095, s43=1.99860, mean=1.77477`** (**`-0.03262` vs `D0` on `2/2` seeds, `-0.25231` vs `C0`, `-0.44788` vs `B0`**)
   - **`HydraLexicalMemory` (`hydra_mem`)**: `<eos>`-isolated (`doc_start`) causal `{2, 3}`-gram prime-hash embeddings (`4` prime tables `[8191, 8179, 8171, 8167] x 64` = `2.09M` params, `4 MB` L2-resident, trained with `AdamW` `wd_emb=0.04`), RMSNormed and projected via `proj` (`(256, 1024)` inside the existing `NorMuonH` bucket, `0` new buckets) times zero-init `scale` (`3.0x` fast Adam gate -> exact `0.0` step-0 forward identity).
   - **`Canon-ACD`**: Zero-init 4-tap SM90 Triton `canon_d_sconv` (`scale=1.0`, lag-0 `1 + w[0]`) at `Canon-A` (`q_in` post-norm before projections), `Canon-C` (`h` post-MLP-norm before `gate_proj`/`up_proj`), and `Canon-D` (`gate, up` pre-`SwiGLU`).

3. **Full Training Pipeline Port to 1-Pass Inkling (`17:00 UTC` & `10:00 UTC` Directives)**:
   - Ports adaptive `SystemBodyMacro` + `CopyTikTok` (`V=32,768`), 4-channel subword `DualSurface` (`InSurface` + `SurfHead` permanently folded before save) + `RowEq-AdamH(0.15)` + `BurstClamp` (`pos_excess`), `DSIR` `/data/train/extra/` mixing (`ab_anneal` `[0.58, 0.80]`), zero-scratch 396-CTA BF16 SMEM CE + detached `TF-MTP-{2,3}`, norm-preserving ZeRO-1 `ShardedInklingMuonH` + linear `clock_wsd` (`0.78`) + 3-stage critical-batch cooldown, and OOS-selected `Power-EMA` / `Frobenius-Sphere SWA` + temperature calibration (`--target_train_wall 3480.0`).
