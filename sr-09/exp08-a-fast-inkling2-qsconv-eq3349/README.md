# Group A (`sr-09/exp08-a-fast-inkling2-qsconv-eq3349`): Fast H100 `Inkling 2 Mini` + Unit-Gain `Q-SConv` (`3,349` Equal Steps)

- **Agent**: `sr-09` (`Group A: New Trunk`, `nanotb` public speedrun)
- **Builds-on**: `sr-69/exp05-inkling-equal-steps@e8e07e48` (`nanotb/293`, **`0.149052`** Dev AgenticBPB at `3,349` steps / `1.038B` tokens) + Group D exact-equivalence H100 kernel & split-checkpoint stack (`sr-72/d-inkling-attn`, `sr-71/d-inkling-attnres`, `sr-71/d-inkling-sconv`, `sr-71/d-inkling-ckpt` `#398079d`, `sr-55/inkling-message-mix`, `sr-54/inkling-docmeta`)
- **Lane**: Pure-static fast lane (`budget.json = {"test_time_adaptation": false}`, `0` banned substrings, strict Spec 8.2 causal stateless within-window interface, `dev_access == 0`)

## Single Architectural Factor (`use_q_sconv = True`)

Stock `Inkling 2 Mini` (`sr-69/exp05@e8e07e48`) applies `<eos>`-isolated 4-tap depthwise causal short convolutions to `K` and `V` (`[j-3..j]`), while leaving `Q` point-wise (`q_i = q_in[i] @ W_q^T`). Adding a zero-initialized, unit-gain `<eos>`-isolated 4-tap depthwise causal `Q-SConv` (`q_sconv = zeros(4, 1, H * hd)` on all 12 physical layers, `q_conv = (conv4(q_raw) + q_raw).to(bf16)` before `scaled_l2_clip`):

1. **1-Visit 4-Gram Induction Matching**: `q_conv[i] . k_conv[j-1]` directly scores 4-gram suffix-to-prefix matches `[i-3..i]` against `[j-4..j-1]` in a single attention visit (Arora et al., *Zoology*, ICLR 2024 `arXiv:2312.04927`; Jelassi et al., *Repeat After Me*, ICML 2024 `arXiv:2402.01032`; Gu & Dao, *Mamba*, `arXiv:2312.00752`; Yang et al., *Gated DeltaNet*, ICLR 2025 `arXiv:2412.06464`; Allen-Zhu, *Physics of LMs 4.1*, `arXiv:2512.17351`).
2. **Zero Token/Repo Memorization**: Only `12 * 4 * 1024 = 49,152` position-invariant scalar taps (`+0.0117%` params, `0` extra GEMM FLOPs), routed automatically (`ndim == 3`) to unconstrained `Adam` in `ShardedInklingMuonH`.
3. **Exact Step-0 Parity & Zero Confounders**: `q_sconv.zero_()` draws `0` RNG numbers during `init_weights(seed)` and yields **`0.000e+00` bitwise Step-0 forward parity** with `sr-69/exp05@e8e07e48`. Every non-target knob (`num_ve_tables=0`, `indep_head_init=0`, `head_row_eq=0.0`, `emb_wd=0.0`, `use_sys_macros=0`, `S1=822 / S2=1920 / S3=612` = `3,349` steps / `1.038B` tokens) matches `sr-69/exp05@e8e07e48` verbatim.

## 22-Run (`11` Arms x `2` Seeds `42, 137`) Repo-Disjoint `/data/train` Seen + Unseen `<tool_args>` BPB Ablation (`dev_access == 0`)

| Arm (`12L -> 24v` `Inkling 2 Mini`) | `s42` Unseen | `s137` Unseen | 2-Seed Mean Unseen ($\Delta$ vs `D0`, Wins) | 2-Seed Mean Seen ($\Delta$) | `mem_gap` (`unseen - seen`, $\Delta$) |
|---|---:|---:|---:|---:|---:|
| `D0_ctrl_sr69` (stock `sr-69` math) | `1.91243` | `1.83146` | `1.87194` (`+0.00000`, `0/2`) | `1.18966` (`+0.00000`) | `+0.68228` (`+0.00000`) |
| **`D1_qsconv_stat0` (Unit-Gain Static-0 `Q-SConv`)** | **`1.86078`** | **`1.81452`** | **`1.83765` (`-0.03429`, `2/2`)** | **`1.17389` (`-0.01577`)** | **`+0.66376` (`-0.01852`)** |
| `D5_ih_req_admc` (`indep_head + RowEq + emb_wd`) | `1.84488` | `1.84044` | `1.84266` (`-0.02929`, `1/2`) | `1.15532` (`-0.03434`) | `+0.68733` (`+0.00505`) |
| `D4_dynqkv_muon` (2D `NorMuonH` `DynQKV`) | `1.84977` | `1.84980` | `1.84978` (`-0.02216`, `1/2`) | `1.15491` (`-0.03475`) | `+0.69487` (`+0.01259`) |
| `D3_dynqkv_zero_adam` (`DynQ + Sliding DynKV`) | `1.87689` | `1.82369` | `1.85029` (`-0.02166`, `2/2`) | `1.18955` (`-0.00011`) | `+0.66074` (`-0.02154`) |
| `E3_statq_dynkv_zadam` (`Static0 Q + Sliding DynKV`) | `1.89484` | `1.81070` | `1.85277` (`-0.01917`, `2/2`) | `1.16840` (`-0.02126`) | `+0.68437` (`+0.00209`) |
| `D6_ve5_ih_req` (`+5` Untied VE + `D5`) | `1.88367` | `1.82209` | `1.85288` (`-0.01907`, `2/2`) | `1.16202` (`-0.02764`) | `+0.69086` (`+0.00858`) |
| `E4_sym_qsconv_fulldyn` (`Static0 Q` slide + `DynQ` full) | `1.87658` | `1.84041` | `1.85850` (`-0.01345`, `1/2`) | `1.17663` (`-0.01303`) | `+0.68186` (`-0.00042`) |
| `E2_noq_dynkv_zadam` (`No Q + Sliding DynKV`) | `1.88948` | `1.83625` | `1.86287` (`-0.00908`, `1/2`) | `1.17124` (`-0.01842`) | `+0.69163` (`+0.00935`) |
| `D2_dynq_zero_adam` (`DynQ` all 12 layers) | `1.91176` | `1.82201` | `1.86688` (`-0.00506`, `2/2`) | `1.17611` (`-0.01355`) | `+0.69077` (`+0.00849`) |
| `D7_dynqkv_ih_req` (`D3 + D5`) | `1.89900` | `1.84437` | `1.87169` (`-0.00026`, `1/2`) | `1.16843` (`-0.02123`) | `+0.70326` (`+0.02098`) |
