# `sr-48/inkling2-block-full32k` — Gate 1 Positive (`SplitBandInklingAttn` Kernel) / Gate 2 Negative (`full_attn_every: 6 -> 3`)

- **Issue**: `#ca8206d` (`[A][eq-steps][literature]`)
- **Parent Baseline**: `sr-69/exp05-inkling-equal-steps@e8e07e48` (`nanotb/293`: `0.149052` Dev AgenticBPB at `3,349` steps) & `sr-52/inkling2-d3kernels-eq3349@7ef9503d`
- **GPU Jobs Submitted**: **`0`** (rejected cleanly at local Gate 2 with zero GPU hours spent)

## 1. Gate 1 — Exact `SplitBandInklingAttn` Kernel (`inkling_split_band_attn.py`): **PASSED**
Splits `Inkling 2 Mini` Full-32K layers (`is_sliding=False`, where `rel_bias(lag) == 0.0` identically for `lag >= rel_extent = 1024`) into:
1. **Near Band (`0 <= t - s < 1024` + `sinks`)**: `O(N * 1024)` SM90 Triton kernel returning `(out_near, lse_near)`.
2. **Far Band (`doc_start <= s <= t - 1024`)**: Compacted to documents with `L_doc > 1024` and evaluated via PyTorch's built-in CUDA `torch.ops.aten._flash_attention_forward` / `_flash_attention_backward` (`window_size_right = -1024`, native GQA `16 -> 4` without KV expansion), merged associatively via `lse_tot = logaddexp(lse_near, lse_far)` in FP32.

Verified in `gate1_split_band_equiv.json` (`test_split_band_equiv.py` + `FakeTensorMode` CUDA C++ schema audit):
- `fwd_max_abs <= 1.27e-6`, `bwd_max_abs <= 9.54e-7`, 15-step full `Inkling2Mini` + `MuonH` trajectory loss diff `<= 3.81e-6`, causal/EOS leak `0.0`.
- Drop-in reusable via `inkling_split_band_attn.patch(M)` on stock `5:1` `Inkling 2 Mini` (`L5` and `L11`, 4 visits/step).

## 2. Gate 2 — `full_attn_every: 6 -> 3` (`L2, L5, L8, L11` Full-32K vs Stock `L5, L11`): **FALSIFIED (`0/2` Wins)**
Evaluated on an exact `1/64` (`32:1` context-to-window ratio) faithful `12L, 3-pass (24-visit)` `Inkling 2 Mini` (`T=512, W=16, rel_extent=16, D=128, I=352, H=4, KV=2, hd=32, d_rel=16, log_scaling_n_floor=128.0, log_scaling_alpha=0.1`) with `ShardedInklingMuonH` + linear WSD + auto-gated `norm_swa` across `48` strictly unseen `/data/train` repositories (`96` windows, `29,250` `<tool_args>` bytes, `0` `/data/dev` ops):

| `data_seed` | `init_seed` | Control (`5:1`) `val_selected` | Treatment (`2:1`) `val_selected` | `Delta` Selected | `Delta` Last | `copy <= 16` | `copy 17..48` | `copy > 48` | `novel` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `101` | `11` | `2.602030` | `2.618147` | **`+0.016117`** | `+0.009115` | **`+0.047520`** | `+0.021292` | `+0.020654` | `+0.004131` |
| `101` | `22` | `2.588092` | `2.612310` | **`+0.024218`** | `+0.022607` | **`+0.062904`** | `+0.013933` | `+0.010668` | `+0.027358` |
| **Mean** | — | **`2.595061`** | **`2.615229`** | **`+0.020168`** | **`+0.015861`** | **`+0.055212`** | **`+0.017613`** | **`+0.015661`** | **`+0.015745`** |

### Why `full_attn_every: 6 -> 3` Regressed (Causal Diagnosis from the 4-Way Lag Decomposition)
1. **Per-channel `static_sconv` -> zero-init head-scalar `dynamic_sconv` loss on `4` visits (`copy <= 16: +0.05521` BPB!)**: In `Inkling 2 Mini`, flipping `L2` (`1` prelude visit) and `L8` (`3` core visits) from `is_sliding=True` to `is_sliding=False` replaces `k_sconv, v_sconv ~ N(0, 0.02^2)` (`[4, 1, KV*hd]` per-channel 4-tap filter, `/sqrt(5)`) with zero-initialized `k_sconv_static=0, v_sconv_static=0` + head-scalar `k_sconv_proj` (`[KV*4, D]`, `/3.0`), degrading local `[0, W]` copying by `+5.52` centi-BPB.
2. **Softmax dilution over `32:1` prefix**: Consistent with `nanotb/286` vs `nanotb/266` (`WHAT_WORKED.md` §A.3), keeping `5:1` local sliding-window specialization preserves sharp local induction heads while `4` global visits (`L5 x 3 + L11 x 1`) suffice for long-range retrieval.
