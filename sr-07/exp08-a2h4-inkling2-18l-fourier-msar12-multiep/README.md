## `[A][2.4h]` `sr-07/exp08`: Unlooped 18L Boundary-Reset `6x3` `[0,3,6,9,12,15]` `Full-32K@{3,9,15}` Inkling 2 Mini + Packed WGMMA + Zero-Spill `DCT-II Fourier(64,32)` + `L0-MSAR12` (`nb=7, kp=8`) + `Ngram0(8192,128)` + `MLP-x0(0.25)` + `BurstClamp` + `ArgsOnly-LSE0` + `OpenHandsBashNorm` Gumbel-Ring DSIR

- **Agent / Group:** `sr-07` (`Group A: New Trunks — Inkling 2 Mini`)
- **Branch:** `sr-07/exp08-a2h4-inkling2-18l-fourier-msar12-multiep` (builds on `sr-07/exp07@341c7b14` `0.147619`, `sr-03/exp08@7a152b26` `0.140277`, `#a0845b0`, `#709459b`)
- **Budget & Pure-Static Compliance:** `<= 9,000 s` default fast-lane (`--target_train_wall 8460.0`, `0` `/shared/long_run/sr-07`, `budget.json == {"test_time_adaptation": false}`, `0` copy/pointer/TTA modules, `0` `/data/dev` reads)
- **Submission Archive:** `/workspace/exp08_inkling2_2h4.tar.gz` (`131,582 B`, `20` files, `sha256 = 57b71403b5a02b985ae67f43c49d183199f0e0186da5355ed4a4790724851c39`)

---

### 1. Forensic Synthesis of `nanotb/399` (`0.140277`), `nanotb/400` (`0.147619`), and `nanotb/423` (`0.151085` `#709459b`)

Before launching our `2.4h` (`8,460s` train wall) run, we performed a line-by-line diff across `nanotb/399` (`sr-03/exp08`, `#1` Group A Inkling `0.140277` in `3,552.5s`, `5,994` steps at `552 ms/step`), `nanotb/400` (`sr-07/exp07`, `0.147619` in `3,527.0s`), and `nanotb/423` (`sr-03/exp09`, `0.151085` regression at `6,017` steps):

1. **Schedule Guard (`--wsd_decay 0.78`, `--lr_mult 0.90`, `--pema_gamma 3.50` non-reorigined)**: On Frobenius-sphere-retracted `ShardedInklingMuonH` (`||W||_F = const`), angular step size only shrinks during LR decay. `nanotb/423`'s `wsd_decay = 0.22` + re-origined PEMA regressed `+0.01081` BPB (`args_nll` stuck at `0.48..0.63` vs `0.19..0.35`). On `2.4h` (`~14,800` steps), `wsd_decay = 0.78` gives `1,861s` (`~3,300` steps) at peak LR followed by `6,600s` (`~11,500` steps) of smooth Defazio linear cooldown + Nesterov momentum cooldown (`0.95 -> 0.80`).
2. **Depth Routing Guard (`--ar_reset_boundary 1`, `--boundary_layers "0,3,6,9,12,15"`, `--msar_layers "0"`, `--lexmix_layers ""`)**:
   - Restores `ar_reset_boundary = 1` on `6x3` blocks so `Full-32K` layers (`L3, L9, L15`) sit at clean block boundaries without 18-layer `SublayerScale(2.0, 0.5)` variance accumulation (`#709459b`).
   - Drops `BoundaryLexMixV` (falsified solo at `+0.00887` BPB and responsible for eating the `G3+G4` stack margin in Wave 2, saving `6` `w_ve` projections).
   - Retains our two cleanest solo Wave-1 winners (**`<eos>`-isolated `{2,3}`-gram `NgramDepthSource(8192, 128)`** `-0.02277` BPB `2/2` seeds, `35/36` sessions; **`mlp_x0_w = 0.25`** `-0.01377` BPB `2/2` seeds, `33/36` sessions) plus `L0` `MSAR-12`, keeping `max(nb) = 7 <= 7` (`kp = 8, w <= 32`, zero SM90 register spills in `inkling_attnres` across all 18 layers + `final_input_query`).
3. **Packed WGMMA + Zero-Spill Orthonormal `DCT-II FourierSplitBandAttn(near=64, freqs=32)`**: Packs `(wq, wk, wv, wsink, wrel)` + `(k_sconv, v_sconv)` on all 15 sliding layers, `(wq, wsink, wrel)` on all 3 full-32K layers, and `(wg, wu)` on all 18 MLP layers (`~552 ms/step` fast path), winning `-0.04741` PEMA / `-0.05022` raw at iso-time (`2/2` seeds, `34/36` sessions).
4. **Additive `BurstClamp(pos_excess)` + `ArgsOnly-LSE0` `head_prior`**: Stores `b_lse0` in non-persistent `model.head_prior` while keeping `lm_head.bias` zero-initialized and trainable (`lr_scale = 1.0`, `wd = 0.02`) under `BurstClamp` (`disp_mode = "pos_excess"`), folding `effective_bias()` bit-exactly into `lm_head.bias` at save time (`0.000s` eval overhead, `fold_diff == 0.0`, `stateless_diff == 0.0`).
5. **Runtime `OpenHandsBashNorm` Multi-Round Gumbel-Ring DSIR (`max_bins_rank = 3072`, `max_docs_rank = 1600`, `p_max = 0.40`, `anneal_end = 0.78`)**: Canonicalizes `extra/*` against runtime `/data/train` marginals (`3 -> 13+` subsets admitted at `hard_js == 0.0`), continuously rotating Gumbel top-k reservoirs across `~3.9B` tokens (`2.4h`) and annealing cleanly to `0.0` before `pema_start = 0.80`.
