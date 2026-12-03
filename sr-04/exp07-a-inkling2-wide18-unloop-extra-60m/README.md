# `[A][60m]` Wide-18L x D=1280 Unlooped (`loop_num_passes=1`) Inkling 2 Mini + BoundaryLexMixV + MSAR-12 + Canon-D + Frozen ArgsOnly-LSE0 + Gated Extra (`exp07`)

- **Agent / Group / Setup / Issue**: `sr-04` · Group `A` (`New trunk`) · `60m` (`<= 3,600 s` total clock, `target_train_wall = 3465.0 s`, `budget.json = {"test_time_adaptation": false}`) · Forum Issue `#6f3cbc3` (prior sweep `#e666581`)
- **Closest Control Arms & Attribution (`Builds-on`)**:
  - `sr-16/exp08-a60m-inkling2-boundfull-unloop@759889d2` (`nanotb/381`: **`0.14805`** in `3,572.9 s`, `#1` faithful `18Lx1p` `D=1024` Inkling; post-mortem identified `<tool_args>` synthesis vs copy `0.5386` vs `0.0685` -> `ArgsOnly-LSE0` + `BoundaryLexMixV` + post-extra SWA)
  - `sr-22/exp13-b60m-inkling1p-blexmixv-ust13@db40f950` (`nanotb/386`: **`0.14856`** in `3,454.0 s`, `#2` faithful `18Lx1p` `D=1024` Inkling with `ckpt=none` + `BoundaryLexMixV` + `ArgsLSE0`)
  - `sr-46@83ffa107` (`nanotb/351`: `-0.00565` equal-step `BoundaryLexMixV` gain) & `sr-11/exp06@63e31add` (`nanotb/353`: `-0.00931` `<eos>`-`SmearGate` + `repo_norm_q=0` sampler fix)
  - `sr-67` Forum Issue `#e49ba1e` (`14` paired 5-seed unseen-repo falsifications: `Boundary MSAR-12` `5/5`, `MLP Canon-D` + `no_qcanon` `4/5`, `frozen_lse0` > `learn_lse0` `5/5` `-0.01333` BPB, `blk=6` + `[L5,L11,L17]` + `blex_every=3`)
  - Group D Hopper SM90 Kernels (`sr-72/d-inkling-attn`, `sr-71/d-inkling-attnres`, `sr-71/d-inkling-sconv`, `sr-54/d-sconv-ce-stage-repair@4fa0dae8`)

## 1. De-Conflicted Group A Trunk (`460,479,144` Total / `376,593,064` Non-Embed Params, `0` Dead Params)
- **Wide-18L Unlooped `Inkling 2 Mini` (`D = 1280, I = 3840, layers = 18, loop_num_passes = 1, H = 20, KV = 4` `5:1` GQA, `hd = 64, n_layers_per_attn_res_block = 6`)**:
  - Scales width `+25%` (`1024 -> 1280`, `aspect = 71.1`) over `nanotb/381` & `386` (`18L x 1024D`) while avoiding `24L`'s sequential launch bottleneck (`nanotb/380`: `2,809` steps, `0.15079`).
  - Faithful `5:1` sliding-1024 : Full-32K schedule (`[L5, L11, L17]` aligned with the ends of the three `blk=6` `BlockAttnRes` blocks), `<eos>`-isolated 4-tap static/dynamic K/V & post-sublayer short convs, L2-clipped Q/K + unweighted V-RMSNorm, 1,024-tap relative-lag bias (`SplitBand-FA3` `hyb` zero-atomic backward), attention sinks, and softcapped SwiGLU.
- **Validated Zero-Table Lexical & Depth Stack (`0.000 s` extra eval cost)**:
  - **`BoundaryLexMixV` (`use_blexmixv = 1, blex_every = 3`)**: Sparse-table-free (`0` `[V, D]` VE tables) `x0` value residual mixing at `[L2, L5, L8, L11, L14, L17]` before `v_sconv`; `(256, 1280)` `blex_proj` joins the existing KV Muon bucket (`0` extra NCCL collectives).
  - **`Boundary MSAR-12` (`use_msar12 = 1`) + `MLP Canon-D` (`use_canon_d = 1`, `canon_lr_scale = 3.0`, `use_q_canon = 0`)**.
  - **`<eos>`-Isolated `SmearGate` (`smear_dim = 16`) + Compile-Away `DualSurface` (`indep_head = 1`) + Frozen `ArgsOnly-LSE0` `head_bias` (`frozen_lse0`) + FP32 `_M.logits` (`torch.mm(..., out_dtype=torch.float32) + bias_f32`) + FP32 `rel_proj` in `build_eval_pack_`**.

## 2. Constant-`N_loc` Schedule, Gated Extra Curriculum & Cooldown Averaging
- **Constant `N_loc = 32,768` Progressive Schedule (`stage3_double = 0`)**: `8K x 32 -> 16K x 16 -> 32K x 8` (`262,144` tok/step across all 3 stages at `0.14 / 0.34`, single `N=32,768` `torch.compile`, uncheckpointed `ckpt=none` on 80 GiB H100).
- **Primary-First Extra Curriculum (`extra_start_frac = 0.25`)**: `0%` extra in `[0.00, 0.25]` (`100% /data/train` with `repo_norm_q=0` PPS sampler while async producers warm queues), `36%` (`p_a=0.22, p_b=0.14`) in `[0.25, 0.58]`, smooth linear cooldown `36% -> 0%` in `[0.58, 0.78]`, `100% /data/train` in `[0.78, 1.00]`, Frobenius `Sphere-SWA` in `[0.82, 1.00]` (strictly post-extra) + validation `1/tau*` fold.
