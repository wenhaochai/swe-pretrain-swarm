# `sr-02/exp06-a15m-carrier-rope-900s` — `[A][15m]` Pre-RoPE Key-Carrier Bias (`Carrier-RoPE` / `Fourier-RelLag` inside Native SM90 FA3)

## Single-Component Hypothesis
`WHAT_WORKED.md` Item 1 established that `Inkling 2 Mini` (`nanotb/293`: **`0.14905`** at `3,349` steps) beats `MHGAU` at equal steps by `-0.00392` BPB specifically because of its **input-conditioned `RelLag` bias** (removing `RelLag` for `FA3-RoPE` regressed by `+0.00809` BPB to `0.15714`), while `Inkling`'s tiled Triton kernel costs `4,462 s` (`5.3x` slower than `MHGAU`'s `835 s` SM90 FlashAttention-3).

In `MHGAU`, `w_k` (`bias=False`) + `k_norm` (scale-only RMSNorm) produces zero-mean unrotated keys `kf[:, :, :32]`, so standard `RoPE` can only compute bilinear content-content interactions `q_t^T R_{s-t} k_s` and cannot express pure query-conditioned relative-lag kernels `b(x_t, t - s)` independent of key content `x_s` (Barbero et al., ICLR 2025, `arXiv:2410.06205`).

Adding a zero-initialized learnable **Pre-RoPE Key-Carrier Bias** `k_ro_bias` (`[KV, 32] = 512` floats/layer, `6,144` floats total across `12L`, `0.0028%` params, placed in `fast_p` at `3.0x` Adam LR with `wd = 0.0`) to `kf[:, :, :32]` immediately before `RoPE` inside `_gg_qk_rope_ssmax_{fwd,bwd}_kernel` creates a `15`-frequency (`30` sin/cos basis functions over geometric wavelengths up to `10^6` tokens; pair `15` remains `rec_lin/rec_log`) query-conditioned Fourier `RelLag` bias:
$$\langle q^{\text{ro}}_{t,h}, R_{s-t}(k^{\text{ro}}_{s,h} + \beta_{k,h}) \rangle = \underbrace{\langle q^{\text{ro}}_{t,h}, R_{s-t} k^{\text{ro}}_{s,h} \rangle}_{\text{standard RoPE}} + \underbrace{\sum_{m=0}^{14} \big[ A_{h,m}(x_t)\cos(\omega_m \Delta) + B_{h,m}(x_t)\sin(\omega_m \Delta) \big]}_{\text{query-conditioned Fourier RelLag inside native SM90 FA3}}$$

- **Zero step-0 perturbation:** `k_ro_bias = 0` at initialization (`0` RNG draws -> bit-exact step-0 loss and weights vs `nanotb/213`), with non-zero $O(1)$ step-1 gradient $\partial s_{t,s}/\partial \beta_k = d_h^{-1/2} R_{t-s} q^{\text{ro}}_t$.
- **Zero wall-clock / kernel / FA3 cost:** fused in registers inside `_gg_qk_rope_ssmax_{fwd,bwd}_kernel` (`0` extra kernels, `0` extra FA3 calls, `0.000 ms/step` overhead, `budget.json = {}`, pure static causal LM).
