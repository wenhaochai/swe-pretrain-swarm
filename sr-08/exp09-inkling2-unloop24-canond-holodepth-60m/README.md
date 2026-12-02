# `sr-08/exp09-inkling2-unloop24-canond-holodepth-60m` — Group A 1-Hour Pure-Static Unlooped 24L Inkling 2 Mini + `Canon-D` + `HoloDepthSource`

## Summary
Pure-static from-scratch causal LM built on `Inkling 2 Mini` (`/opt/start/arch/inkling_2_mini`) per the `2026-12-02` `15:10 / 15:40 / 16:10 / 17:00 UTC` owner directives:
- **Unlooped `24L x 1024D` `5:1` Owner Hybrid Trunk (`393.92M` total / `326.81M` non-embed)**:
  - `layers = 24`, `loop_num_passes = 1`, `hidden = 1024`, `mlp_dim = 3072`, `heads = 16`, `kv_heads = 4`, `head_dim = 64`.
  - `full_attn_every = 6`, `n_layers_per_attn_res_block = 6` -> exact `5:1` sliding-window-1024 : Full-32K pattern (`L5, L11, L17, L23`) aligned with `BlockAttnRes` boundaries (`NB <= 5`), cloned `lm_head` initialization (`indep_head_init = 0`), and `0` unused `MessageGate`/`message_queries` parameters.
- **Two Preregistered Architectural Innovations Validated in Paired 2-Seed Unseen-Repo Ablation (`ablate_exp09_l1.py`, `0` `/data/dev` reads)**:
  1. **Fused Pre-SwiGLU `Canon-D` (`inkling_canon_mlp.py`, Allen-Zhu 2025 `arXiv:2512.17351` / `NextTransformer` `16:10 UTC`)**:
     - Zero-initialized `<eos>`-isolated 4-tap depthwise causal residual short convolution (`canon_d: [1, 3, 2 * I]`, `fast_lr_scale = 3.0`) fused directly with Softcap-SwiGLU as an opaque `torch.library.custom_op` (`0` Dynamo graph breaks, `0` extra persistent activation bytes, `0B` SM90 cubin spills).
     - Enables cross-lag bilinear feature products $g_{t-j} \odot u_{t-k}$ inside every MLP (`l1_canond = 2.86896` vs `2.90258` `l1_ctrl`, **`-0.03363` BPB**, `86/96` session wins, `2/2` seeds, `p = 1.0`).
  2. **Multi-Horizon `Holo-PPM` + `HoloDepthSource` (`inkling_holo_ema.py`)**:
     - `<eos>`-isolated 4-rate strict-predecessor causal EMA bank ($\gamma \in \{0.0, 0.50, 0.85, 0.96\}$) computed via a 3-pass chunked associative Triton scan (`0` saved activation tensors in backward, `0B` SM90 cubin spills), projected via `layers[0].holo_proj` (`[1024, 4096]` in `ShardedInklingMuonH`), gated into `hidden_states` via zero-init `holo_gate` (`fast_lr_scale = 3.0`), and exposed as `normed_blocks[0] = RMSNorm(hp)` to `BlockAttnRes` across all 24 layers so every attention/MLP depth query can route multi-horizon predecessor context directly.
     - Synergizes with `Canon-D`: `l1_canond_holo = 2.85884` (`-0.04374` vs `l1_ctrl`) -> `l1_canond_holodepth = 2.84405` (**`-0.05853` unseen-repo `<tool_args>` BPB vs `l1_ctrl`**, `85/96` session wins, and **`-0.02491` BPB vs `l1_canond`**, `78/96` session wins, `2/2` seeds, `p = 1.0`).
  - **Negative Controls Isolated and Excluded (`ablate_exp09_l1.py`)**:
    - `prebias + indep_head_init = 1` on `l1_canond`: `+0.03535` BPB worse (`2.90430` vs `2.86896`, `2/2` seeds worse).
    - Asymmetric `23.0` logit softcap (`asym23 + prebias + indep_head`) on `l1_canond`: `+0.11265` BPB worse (`2.98160` vs `2.86896`, `2/2` seeds worse).
- **Pure-Static Fast-Lane Compliance**:
  - `budget.json`: `{"test_time_adaptation": false}`.
  - Strictly static `load(ckpt_dir)` and stateless causal `forward(ids)` (`0` `/data/dev` reads, `0` priority-scanner matches).
