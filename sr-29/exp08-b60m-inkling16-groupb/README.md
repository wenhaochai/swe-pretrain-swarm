# `sr-29` `exp08`: Group B `[B][60m]` Unlooped 16L Inkling 2 Mini + SM90 Hyb-FA3 + Curated Primary-First `+extra/` + `ArgsOnly-LSE0` + `SmearGate`

## Hypothesis & Group B Design (`02:45 UTC` Owner Directive)
Ports the full Group B data-efficiency, curated `/data/train/extra/` streaming, and zero-overhead lexical/unigram prior stack onto the 1-pass `16L x 1024D` `Inkling2Mini` trunk (`3:1` SWA-1024 : Full-32K at `L3, L7, L11, L15`, `BlockAttnRes` `block=4`, `checkpoint_loop=False`, `0%` ZeRO-1 padding):

1. **SM90 Hopper Kernel Stack (`KERNELS.md` All 5 Pre-Submit Guards Applied)**:
   - `SplitBandInklingAttn` with SM90 FA3 (`kernels-community/flash-attn3` v1) + `BIAS_MODE = "hyb"` (`DENSE_DRL = True` + 2 TensorCore matmuls, zero `tl.atomic_add`, zero register spills) + `not torch.is_grad_enabled()` score-time fast path.
   - `inkling_static_sconv`: reverse-tap `dx` summation + padded full-`N` `dw` + explicit `torch.empty((N, C))` stride guard.
   - `inkling_attnres`: `out.squeeze(0)` (`-2.75 GiB` `select_backward` allocations/rank/step).
   - FP32 `rel_proj.weight` excluded from `_BF16_PRECAST_SUFFIXES`; zero `sys.modules[__name__]` in `model.py`.

2. **Group B Curated Primary-First `/data/train/extra/` Stack (`extra_stream.py` + `train.py`)**:
   - **Primary-First Ramp (`INKLING.md:8,70` fix for `nanotb/377, 386`)**: `0%` `+extra/` until `t_frac = 0.22` so primary `/data/train` (`resolved == 1`, `prompt_cap = 2`, `repo_pow = 0.50`) achieves high-coverage first-epoch convergence before any extra tokens enter; linear ramp `0.22 -> 0.30` to `(p_t0=0.20, p_t1=0.05)`, plateau `0.30 -> 0.50`, cosine decay `0.50 -> 0.78` to `(0.0, 0.0)` before Stage-3 (`32K x 8 x ga=1`, matching `#1` `nanotb/381` vs `ga=2` `nanotb/387`) + `SWA`/`PEMA` cooldown.
   - **Best-of-3 `ArgDense` Window Selection**: scores 3 candidate windows per `>32K` extra session by `synth_args + 0.85 * copy_args` (`cats == 6, 7`).
   - **Genuine-`<think>` Gate (`admit_thinkwrap = False`), Anti-Loop Filter & Canonicalizers**: rejects non-`<think>` subsets (`sr-44/exp17` & `sr-23/388` `wrap_think` falsification), truncates consecutive duplicate `<tool_call>` loops (`>= 3`), rejects runaway extra sessions (`dup_tc_rate > 0.12`), and normalizes stringified JSON tool calls at runtime with zero hardcoded subset names.
   - **`ExtraRoleGate(0.0, 0.15, 0.25, 1.35)` (`20`-entry category LUT)**: zeroes loss on out-of-distribution extra system/user/tool-output scaffolding (`cats 10, 11, 12 -> 0.0`) while concentrating extra gradient onto `<tool_args>` (`1.35x` synth, `1.175x` copy).

3. **Lexical, Unigram & Trunk Upgrades**:
   - **`ArgsOnly-LSE0` (`lm_head.bias`)**: holdout-disjoint Laplace-smoothed `<tool_args>` (`cats in {6, 7}`) log-prior (`scale = 0.50`) shifted so `logsumexp(b) == 0.0` (`z_loss * lse^2` invariant), wired through `FusedDenseBF16CE` (`torch.addmm`), `MTP-{2,3}`, `eval_static_val_bpb`, `1/tau*` temperature calibration, and `nanotb.score`.
   - **`<eos>`-Isolated `SmearGate` (`use_smear = True`)**: `T=1` causal-safe (`prev_h = 0` at `n_toks == 1`, `causal_check` exact).
   - **Active `HomoConj-CE` (`beta_conj_max = 0.08`)** + **4-channel `DualSurface`** (`fold_dual_surface_()`) + **`CopyTikTok` (`V=32,768`)** + **Dual-Corpus `SystemBodyMacro(4)`** + **Norm-Preserving `ShardedInklingMuonH` (`fball_head_scale = 1.0`)**.
