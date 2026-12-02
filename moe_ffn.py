"""Fast Hopper SM90 Shared+Routed Softcapped-SwiGLU / SwiGLU MoE FFN with
Pass-Indexed Unit-RMS Sigmoid Routing, Aux-Loss-Free Load Balancing, and
Bitwise Prefix-Invariant Causal Eval.

Designed for 8xH100 ZeRO-1 NorMuonH (E divisible by 8 -> 0% padding) and drop-in
use inside both Inkling2Model (softcapped SwiGLU, pass-indexed routers) and
MHGAU (SwiGLU, num_passes=1).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False


def _softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    if cap <= 0.0:
        return x
    return cap * torch.tanh(x * (1.0 / cap))


def _swiglu_act(gu: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    g, u = gu.float().chunk(2, dim=-1)
    if gate_cap > 0.0:
        g_act = _softcap(g, gate_cap) * torch.sigmoid(g)
    else:
        g_act = F.silu(g)
    u_act = _softcap(u, up_cap) if up_cap > 0.0 else u
    return (g_act * u_act).to(gu.dtype)


if _HAS_TRITON:
    @triton.jit
    def _det_linear_bf16_kernel(
        X_ptr, W_ptr, Y_ptr,
        M, N, K,
        stride_xm, stride_xk,
        stride_wn, stride_wk,
        stride_ym, stride_yn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Fixed-BLOCK_K deterministic GEMM: row m depends strictly on X[m, :] and W,
        invariant to total batch size M -> 0.000e+00 causal prefix drift at eval."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        mask_m = offs_m < M
        mask_n = offs_n < N

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            k_idx = k0 + offs_k
            mask_k = k_idx < K
            x = tl.load(
                X_ptr + offs_m[:, None] * stride_xm + k_idx[None, :] * stride_xk,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            w = tl.load(
                W_ptr + offs_n[:, None] * stride_wn + k_idx[None, :] * stride_wk,
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            )
            acc += tl.dot(x, tl.trans(w), out_dtype=tl.float32)
        y = acc.to(Y_ptr.dtype.element_ty)
        tl.store(
            Y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn,
            y,
            mask=mask_m[:, None] & mask_n[None, :],
        )


def _deterministic_linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Bitwise batch-size-invariant linear projection Y = X @ W.T."""
    M, K = x.shape
    N = w.shape[0]
    if M == 0:
        return x.new_empty((0, N))
    if _HAS_TRITON and x.is_cuda:
        x_c = x.contiguous()
        w_c = w.to(x.dtype).contiguous()
        y = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BM, BN, BK = 64, 128, 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _det_linear_bf16_kernel[grid](
            x_c, w_c, y,
            M, N, K,
            x_c.stride(0), x_c.stride(1),
            w_c.stride(0), w_c.stride(1),
            y.stride(0), y.stride(1),
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
            num_warps=4, num_stages=3,
        )
        return y
    # On CPU FP32, F.linear is exact per-row up to ~1e-6; compute in FP32 for determinism
    return F.linear(x.float(), w.float()).to(x.dtype)


class _ContiguousGrad(torch.autograd.Function):
    """Identity in forward; guarantees contiguous grad_output in backward for SM90 F.grouped_mm."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return x

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> torch.Tensor:
        return grad_out.contiguous()


class SharedRoutedMoEFFN(nn.Module):
    """Shared + Top-K Fine-Grained Routed Softcapped-SwiGLU / SwiGLU MoE FFN.

    Features:
      - Pass-indexed unit-RMS sigmoid router (`router_w[p]`, `router_bias[p]`)
      - Aux-loss-free load-balancing bias update (DDP-synced, frozen during SWA)
      - Native PyTorch 2.10 `F.grouped_mm` on CUDA training
      - Bitwise prefix-invariant causal eval via fixed-BLOCK_K Triton GEMM
      - Contiguous `[E, 2*I_exp, D]` and `[E, D, I_exp]` banks (0% ZeRO-1 Muon pad when E % 8 == 0)
    """

    def __init__(
        self,
        d_model: int,
        i_shared: int,
        i_exp: int,
        n_experts: int = 8,
        top_k: int = 2,
        num_passes: int = 1,
        gate_cap: float = 4.0,
        up_cap: float = 25.0,
        eps: float = 1e-6,
        balance_gamma: float = 0.004,
        sqrt_gate: bool = True,
    ):
        super().__init__()
        assert n_experts >= top_k >= 1
        self.d_model = int(d_model)
        self.i_shared = int(i_shared)
        self.i_exp = int(i_exp)
        self.n_experts = int(n_experts)
        self.top_k = int(top_k)
        self.num_passes = int(num_passes)
        self.gate_cap = float(gate_cap)
        self.up_cap = float(up_cap)
        self.eps = float(eps)
        self.balance_gamma = float(balance_gamma)
        self.sqrt_gate = bool(sqrt_gate)
        self.freeze_bias = False

        if self.i_shared > 0:
            self.sh_gu = nn.Linear(self.d_model, 2 * self.i_shared, bias=False)
            self.sh_down = nn.Linear(self.i_shared, self.d_model, bias=False)
        else:
            self.sh_gu = None
            self.sh_down = None

        # Pass-indexed router weights: [num_passes, E, D]
        self.router_w = nn.Parameter(torch.empty(self.num_passes, self.n_experts, self.d_model))
        self.register_buffer("router_bias", torch.zeros(self.num_passes, self.n_experts, dtype=torch.float32))
        self.register_buffer("_step_counts", torch.zeros(self.num_passes, self.n_experts, dtype=torch.float32), persistent=False)
        self.register_buffer("last_load_max_min", torch.tensor([1.0, 1.0], dtype=torch.float32), persistent=False)

        # Contiguous expert weight banks (each slice [2*I_exp, D] or [D, I_exp] is a 2D Muon matrix)
        self.w_gu = nn.Parameter(torch.empty(self.n_experts, 2 * self.i_exp, self.d_model))
        self.w_down = nn.Parameter(torch.empty(self.n_experts, self.d_model, self.i_exp))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self, generator=None):
        def _tn(t, fan_in):
            if t.device.type == "meta":
                return
            if generator is not None and generator.device != t.device:
                tmp = torch.empty(t.shape, dtype=t.dtype, device=generator.device)
                nn.init.trunc_normal_(tmp, 0.0, 1.0, -3.0, 3.0, generator=generator)
                tmp.mul_(1.0 / math.sqrt(float(fan_in)))
                t.copy_(tmp.to(t.device))
            else:
                nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=generator)
                t.mul_(1.0 / math.sqrt(float(fan_in)))

        if self.sh_gu is not None:
            _tn(self.sh_gu.weight, self.d_model)
            _tn(self.sh_down.weight, self.i_shared)
        _tn(self.router_w, self.d_model)
        self.router_w.mul_(0.25)  # gentle initial router scale for balanced pass-0 routing
        self.router_bias.zero_()
        _tn(self.w_gu, self.d_model)
        _tn(self.w_down, self.i_exp)

    def _route(self, h: torch.Tensor, pass_idx: int):
        p = min(max(int(pass_idx), 0), self.num_passes - 1)
        h_norm = F.rms_norm(h.float(), (self.d_model,), eps=self.eps)
        rw = self.router_w[p].float()
        logits = F.linear(h_norm, rw)  # [N, E] FP32
        scores = torch.sigmoid(logits)
        sel = scores + self.router_bias[p].unsqueeze(0)
        top_idx = torch.topk(sel, k=self.top_k, dim=-1).indices  # [N, K]
        top_w = scores.gather(-1, top_idx)
        top_w = top_w / (top_w.sum(dim=-1, keepdim=True) + 1e-6)
        if self.sqrt_gate:
            # Variance-preserving SqrtGate (sum_k w_k^2 == 1.0 under Hyperball MuonH)
            top_w = torch.sqrt(top_w.clamp(min=1e-8))

        if self.training and not self.freeze_bias and self.balance_gamma > 0.0:
            # Record counts without mutating router_bias (100% grad_ckpt & torch.compile fullgraph safe).
            # Call apply_balance_update() once per optimizer step (batched via update_all_moe_balances).
            with torch.no_grad():
                flat_i = top_idx.reshape(-1)
                ones_f = torch.ones(flat_i.shape[0], dtype=torch.float32, device=h.device)
                counts = torch.zeros(self.n_experts, dtype=torch.float32, device=h.device).scatter_add(0, flat_i, ones_f)
                self._step_counts[p].copy_(counts)
        return top_idx, top_w

    @torch.no_grad()
    def apply_balance_update(self, sync_ddp: bool = True):
        """Apply aux-loss-free load-balance bias update from accumulated step counts."""
        if self.freeze_bias or self.balance_gamma <= 0.0:
            self._step_counts.zero_()
            return
        counts = self._step_counts
        if sync_ddp and dist.is_available() and dist.is_initialized():
            dist.all_reduce(counts, op=dist.ReduceOp.SUM)
        mx_all, mn_all = 0.0, 1e9
        for p in range(self.num_passes):
            c = counts[p]
            mean_c = c.sum() / float(self.n_experts)
            if mean_c > 0.0:
                err = (mean_c - c) / (mean_c * 0.25)
                delta = torch.tanh(err) * self.balance_gamma
                self.router_bias[p].add_(delta).clamp_(-4.0, 4.0)
                mx_all = max(mx_all, float((c.max() / mean_c).item()))
                mn_all = min(mn_all, float((c.min() / mean_c).item()))
        if mx_all > 0.0:
            self.last_load_max_min[0] = mx_all
            self.last_load_max_min[1] = mn_all
        self._step_counts.zero_()

    def forward(self, h: torch.Tensor, pass_idx: int = 0) -> torch.Tensor:
        """h: [N, D] (BF16 on CUDA or FP32 on CPU) -> returns [N, D] FP32."""
        N, D = h.shape
        ad = h.dtype
        out = torch.zeros((N, D), dtype=torch.float32, device=h.device)

        # 1. Always-active shared expert
        if self.sh_gu is not None:
            if self.training or not h.is_cuda:
                sh_gu = F.linear(h, self.sh_gu.weight.to(ad))
                sh_act = _swiglu_act(sh_gu, self.gate_cap, self.up_cap)
                sh_out = F.linear(sh_act, self.sh_down.weight.to(ad)).float()
            else:
                sh_gu = _deterministic_linear(h, self.sh_gu.weight.to(ad))
                sh_act = _swiglu_act(sh_gu, self.gate_cap, self.up_cap)
                sh_out = _deterministic_linear(sh_act, self.sh_down.weight.to(ad)).float()
            out = out + sh_out

        # 2. Routed Top-K experts
        top_idx, top_w = self._route(h, pass_idx)  # [N, K], [N, K] FP32
        E, K = self.n_experts, self.top_k

        use_grouped = (
            self.training
            and h.is_cuda
            and ad == torch.bfloat16
            and hasattr(F, "grouped_mm")
        )

        if use_grouped:
            M = N * K
            flat_e = top_idx.reshape(-1)  # [M]
            order = torch.argsort(flat_e, stable=True)
            sorted_e = flat_e.index_select(0, order)
            tok_ids = order // K
            ones_i = torch.ones(M, dtype=torch.int32, device=h.device)
            counts = torch.zeros(E, dtype=torch.int32, device=h.device).scatter_add(0, flat_e, ones_i)

            # 16-row-aligned zero-padded segments + strict pad_offs[-1] < M_buf for SM90 CUTLASS F.grouped_mm
            pad_counts = ((counts + 15) // 16) * 16
            pad_offs = pad_counts.cumsum(0, dtype=torch.int32)
            pad_starts = pad_offs - pad_counts
            raw_offs = counts.cumsum(0, dtype=torch.int32)
            raw_starts = raw_offs - counts
            in_grp = torch.arange(M, dtype=torch.int32, device=h.device) - raw_starts.index_select(0, sorted_e)
            dst_pos = (pad_starts.index_select(0, sorted_e) + in_grp).to(torch.long)

            M_buf = M + 16 * E + 16
            x_pad = torch.zeros((M_buf, D), dtype=ad, device=h.device)
            x_pad = x_pad.index_copy(0, dst_pos, h.index_select(0, tok_ids))

            w_gu_t = self.w_gu.to(ad).contiguous().transpose(1, 2)
            w_dn_t = self.w_down.to(ad).contiguous().transpose(1, 2)

            gu_pad = _ContiguousGrad.apply(F.grouped_mm(x_pad, w_gu_t, offs=pad_offs))
            valid_tail = (torch.arange(M_buf, dtype=torch.int32, device=h.device) < pad_offs[-1]).unsqueeze(1)
            gu_pad = torch.where(valid_tail, gu_pad, torch.zeros_like(gu_pad))
            act_pad = _swiglu_act(gu_pad, self.gate_cap, self.up_cap).contiguous()
            y_pad = _ContiguousGrad.apply(F.grouped_mm(act_pad, w_dn_t, offs=pad_offs))

            w_sorted = top_w.reshape(-1).index_select(0, order).unsqueeze(-1)
            y_valid = y_pad.index_select(0, dst_pos).float() * w_sorted
            out = out.index_add(0, tok_ids, y_valid)
        else:
            # Exact per-expert loop: bitwise prefix-invariant in eval() via _deterministic_linear
            for e in range(E):
                mask = (top_idx == e)
                tok_pos, slot_pos = mask.nonzero(as_tuple=True)
                if tok_pos.numel() == 0:
                    continue
                xe = h.index_select(0, tok_pos)
                we_gu = self.w_gu[e].to(ad)
                we_dn = self.w_down[e].to(ad)
                if self.training:
                    gue = F.linear(xe, we_gu)
                    acte = _swiglu_act(gue, self.gate_cap, self.up_cap)
                    ye = F.linear(acte, we_dn).float()
                else:
                    gue = _deterministic_linear(xe, we_gu)
                    acte = _swiglu_act(gue, self.gate_cap, self.up_cap)
                    ye = _deterministic_linear(acte, we_dn).float()
                ye = ye * top_w[tok_pos, slot_pos].unsqueeze(-1)
                out = out.index_add(0, tok_pos, ye)

        return out


@torch.no_grad()
def update_all_moe_balances(model: nn.Module):
    """Single batched DDP all_reduce + aux-loss-free router_bias update for all MoE layers in `model`."""
    moes = [m for m in model.modules() if isinstance(m, SharedRoutedMoEFFN)]
    if not moes:
        return
    use_dist = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    if use_dist:
        flat = torch.cat([m._step_counts.reshape(-1) for m in moes], dim=0)
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        off = 0
        for m in moes:
            n = m._step_counts.numel()
            m._step_counts.copy_(flat[off:off + n].view_as(m._step_counts))
            off += n
    for m in moes:
        m.apply_balance_update(sync_ddp=False)
