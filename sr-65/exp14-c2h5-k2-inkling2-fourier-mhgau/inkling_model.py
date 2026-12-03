"""Fused Scaled Inkling 2 Mini (`D=1024`, 12 physical layers -> 24 logical visits = 3 + 3x6 + 3).

Starts directly from `/opt/start/arch/inkling_2_mini/model.py` (Thinking Machines Lab Inkling 2 Mini, Apache-2.0)
and integrates all 5 Group D + Split-Band exact-equivalence SM90 kernel modules:
  1. `inkling_attn_fused` (sr-72 + sr-48 split-band FA): in-tile `tl.dot` + `tl.gather` RelLag-1024 + sinks
     on near band (`FWD_TILE=(64,64,8,2)`, `BWD_TILE=(32,64,8,2)`) + exact varlen FlashAttention on far band
     (`dist >= 1024`, ~3.4x faster Full-32K), with visit bounds shared across sliding & full visits.
  2. `inkling_attnres` (sr-71): fused Triton `block_attn_res` (1.163x faster trunk step, -27% peak VRAM).
  3. `inkling_sconv` (sr-71): `sr71::dyn_sconv` custom ops (3.68x faster `_full_attn_pre`, 1.068x 8xH100 step).
  4. `inkling_static_sconv` (sr-54): `sr54::static_sconv` SM90 Triton custom ops across all 88 fwd + 88 bwd calls
     (eliminates 264 FP32 `F.pad` buffers/fwd + Inductor tap-grad fusion on 20 sliding visits).
  5. `split_ckpt_loop` (sr-71/d-inkling-ckpt): 3-piece loop checkpoint (`ckpt(_pre) -> _attn -> ckpt(_post)`)
     cutting attention forwards per step from 42 -> 24 (1.065x faster at D=1024 on 8xH100, bitwise identical).
  6. `ordered_mix` (sr-55) + `repeat_interleave` sync-free `build_doc_meta` (sr-54) + annealed `NEFTune` + uncapped `lm_head`.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

import inkling_attn_fused as IAF
try:
    import inkling_attn_fourier as IAF_FOURIER
except ImportError:
    IAF_FOURIER = None
import inkling_attnres as IAR
import inkling_canond_swiglu as ICS
import inkling_hydra_msconv as IHM
import inkling_sconv as ISC
import inkling_static_sconv as ISS

_HAS_TRITON = bool(IAF._HAS_TRITON and IAR._HAS_TRITON)
_FUSED_ATTNRES_MOD = IAR if IAR._HAS_TRITON else None

BOS_ID, EOS_ID = 128000, 128001

DEFAULT_INKLING_CONFIG = dict(
    arch="inkling2",
    vocab=32768,
    bos_id=0,
    eos_id=1,
    eot_id=-1,
    hidden=1024,
    inter=3072,
    layers=12,
    heads=16,
    kv_heads=4,
    head_dim=64,
    sliding_window_size=1024,
    full_attn_every=6,
    full_attn_offset=-1,
    d_rel=16,
    rel_extent=1024,
    fourier_rel_near=0,
    fourier_rel_freqs=0,
    log_scaling_n_floor=8192,
    log_scaling_alpha=0.1,
    qk_l2_clip_threshold=16.0,      # 2 * sqrt(head_dim=64)
    rel_l2_clip_threshold=8.0,      # 2 * sqrt(d_rel=16)
    sconv_kernel_size=4,
    sconv_init_std=0.02,
    n_layers_per_attn_res_block=3,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    loop_start=3,
    loop_end=9,
    loop_num_passes=1,
    loop_gate_rank=32,
    indep_head=True,
    sublayer_scale=True,
    post_attn_scale_init=2.0,
    post_mlp_scale_init=0.5,
    mlp_down_radius_scale=1.0,
    reset_boundary=True,
    use_xsa_full=False,
    use_canon_d=False,
    use_hydra=False,
    hydra_dim=64,
    hydra_drop=0.10,
    use_hydra_source=False,
    hydra_source_init_std=0.02,
    num_ve_tables=0,
    use_smear=True,
    use_boundary_lexmix=True,
    lexmix_gate_dim=32,
    lexmix_gate_bias=-1.5,
    use_head_bias=False,
    checkpoint_loop=True,
    split_ckpt_loop=True,
    ckpt_mode="split_mid",
    emb_dropout=0.0,
    neftune_eta=0.0,
    eps=1e-6,
    seq_len=32768,
)


# --------------------------------------------------------------------------------------------- norms & activations
def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w.float(), eps=eps).to(x.dtype)


def rms_norm_f32(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w.float(), eps=eps)


def unweighted_rms_norm_f32(x: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), eps=eps)


def l2_clip(x: torch.Tensor, threshold: float) -> torch.Tensor:
    xf = x.float()
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    return (xf * (threshold / (norm + 1e-6)).clamp(max=1.0)).to(x.dtype)


def scaled_l2_clip(x: torch.Tensor, scale: torch.Tensor, threshold: float) -> torch.Tensor:
    xf = x.float() * scale.float()
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    return (xf * (threshold / (norm + 1e-6)).clamp(max=1.0)).to(x.dtype)


def softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    return torch.tanh(x / cap) * cap


# --------------------------------------------------------------------------------------------- document indexing
def doc_boundaries(ids_2d: torch.Tensor, eos_id: int = EOS_ID):
    """ids [B, T] -> (cu_seqlens int32, max_len int), strictly causal (new doc at window start and after `eos_id`)."""
    B, T = ids_2d.shape
    N = B * T
    dev = ids_2d.device
    if N == 0:
        return torch.zeros(1, dtype=torch.int32, device=dev), 0
    starts = torch.zeros(B, T, dtype=torch.bool, device=dev)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    pos = torch.nonzero(starts.flatten()).flatten().to(torch.int32)
    cu = torch.cat([pos, torch.tensor([N], dtype=torch.int32, device=dev)])
    max_len = int((cu[1:] - cu[:-1]).max())
    return cu, max_len


def build_doc_meta(cu_seqlens: torch.Tensor, n_tokens: int, n_floor: int, alpha: float):
    """Sync-free `repeat_interleave` document metadata builder (sr-54, bitwise identical to `searchsorted`)."""
    dev = cu_seqlens.device
    if n_tokens <= 0:
        z_i = torch.zeros(0, dtype=torch.int32, device=dev)
        z_f = torch.zeros(0, dtype=torch.float32, device=dev)
        z_s = torch.zeros((0, 1), dtype=torch.float32, device=dev)
        return z_i, z_i, z_f, z_s, z_s, z_s
    lengths = cu_seqlens[1:] - cu_seqlens[:-1]
    both = torch.stack((cu_seqlens[:-1], cu_seqlens[1:]), dim=-1)
    bounds = torch.repeat_interleave(both, lengths, dim=0, output_size=n_tokens)
    doc_start, doc_end = (v.contiguous() for v in bounds.unbind(1))
    doc_pos = torch.arange(n_tokens, dtype=torch.int32, device=dev) - doc_start
    log_scale = 1.0 + alpha * torch.log(((doc_pos + 1).float() / float(n_floor)).clamp(min=1.0))
    same1 = (doc_pos[1:] >= 1).float().unsqueeze(-1) if n_tokens > 1 else doc_pos.new_zeros((0, 1), dtype=torch.float32)
    same2 = (doc_pos[2:] >= 2).float().unsqueeze(-1) if n_tokens > 2 else doc_pos.new_zeros((0, 1), dtype=torch.float32)
    same3 = (doc_pos[3:] >= 3).float().unsqueeze(-1) if n_tokens > 3 else doc_pos.new_zeros((0, 1), dtype=torch.float32)
    return doc_start, doc_end, log_scale, same1, same2, same3


# --------------------------------------------------------------------------------------------- causal short convs
static_sconv = ISS.static_sconv
static_sconv_ref = ISS.static_sconv_ref
dynamic_sconv = ISC.dynamic_sconv


def dynamic_sconv_ref(
    x: torch.Tensor,
    dyn_in: torch.Tensor,
    static_w3: torch.Tensor,
    w_proj: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    num_heads: int,
):
    """Reference `dynamic_sconv` for numerical equivalence verification."""
    N, C = x.shape
    hd = C // num_heads
    dt = torch.bfloat16 if x.is_cuda else x.dtype
    xf = x.float()
    dyn_w = F.linear(dyn_in.to(dt), w_proj.to(dt)).float().view(N, num_heads, 1, 4)
    st_w = static_w3.squeeze(1).float().T.view(1, num_heads, hd, 4)
    w = (st_w + dyn_w).permute(3, 0, 1, 2).reshape(4, N, C)
    y = xf * w[0]
    if N > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * w[1]
    if N > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * w[2]
    if N > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * w[3]
    return ((y + xf) * (1.0 / 3.0)).to(x.dtype)


# --------------------------------------------------------------------------------------------- CPU FP32 reference attn
def inkling_attn_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_states: torch.Tensor,
    rel_proj_w: torch.Tensor,
    sinks: torch.Tensor,
    cu_seqlens: torch.Tensor,
    is_sliding: bool,
    window: int,
    rel_ext: int,
) -> torch.Tensor:
    """Exact differentiable FP32 PyTorch reference matching `modeling_inkling2_loop.eager_attention_forward`."""
    N, H, hd = q.shape
    if N == 0:
        return q.new_empty((0, H, hd))
    KV = k.shape[1]
    rep = H // KV
    scale = hd ** -0.5
    rel_logits_all = F.linear(rel_states.float(), rel_proj_w.float())
    idx = torch.arange(N, device=q.device, dtype=torch.int32)
    seg = torch.searchsorted(cu_seqlens[1:], idx, right=True)
    doc_start = cu_seqlens[seg]
    qs = q.float()
    ks = k.float().repeat_interleave(rep, dim=1)
    vs = v.float().repeat_interleave(rep, dim=1)
    scores = torch.einsum("qhd,khd->hqk", qs, ks) * scale
    dist = idx[:, None] - idx[None, :]
    rl = rel_logits_all.permute(1, 0, 2)
    gather_idx = dist.clamp(0, rel_ext - 1).unsqueeze(0).expand(H, N, N)
    pos_bias = rl.gather(-1, gather_idx).masked_fill((dist < 0) | (dist >= rel_ext), 0.0)
    scores = scores + pos_bias
    invalid = (dist < 0) | (idx[None, :] < doc_start[:, None])
    if is_sliding:
        invalid = invalid | (dist >= window)
    scores = scores.masked_fill(invalid.unsqueeze(0), float("-inf"))
    s_col = sinks.float().transpose(0, 1).unsqueeze(-1)
    probs = F.softmax(torch.cat([scores, s_col], dim=-1), dim=-1)[..., :-1]
    return torch.einsum("hqk,khd->qhd", probs, vs).to(q.dtype)


# ---------------------------------------------------------------------------- Block AttnRes & Cross-Pass Message Gate
_BLOCK_AR = IAR.block_attn_res


def message_attn_res_all(prev_normed_blocks: list[torch.Tensor], prev_hidden: torch.Tensor, queries: torch.Tensor, eps: float):
    """In-place accumulated `Inkling2LoopMessageAttentionResidual` (sr-55 `ordered_mix`, -6 GiB FP32 allocs/pass)."""
    p_norm = unweighted_rms_norm_f32(prev_hidden, eps)
    states = [*prev_normed_blocks, p_norm]
    D = p_norm.shape[-1]
    L_loop, Q_num, _ = queries.shape
    qf = queries.float().reshape(L_loop * Q_num, D) * (D ** -0.5)
    scores = torch.stack([F.linear(s.float(), qf) for s in states], dim=-1)
    probs = F.softmax(scores, dim=-1)
    if torch.is_grad_enabled():
        out = probs[:, :, 0:1] * states[0].float().unsqueeze(1)
        for k in range(1, len(states)):
            out = out + probs[:, :, k:k + 1] * states[k].float().unsqueeze(1)
    else:
        out = probs[:, :, 0:1] * states[0].float().unsqueeze(1)
        for k in range(1, len(states)):
            out.add_(probs[:, :, k:k + 1] * states[k].float().unsqueeze(1))
    out_dt = torch.bfloat16 if prev_hidden.is_cuda else prev_hidden.dtype
    return out.to(out_dt).permute(1, 0, 2).reshape(L_loop, Q_num, -1, D)


def _msg_gate_fn(
    h: torch.Tensor,
    m: torch.Tensor,
    w_down: torch.Tensor,
    w_forget: torch.Tensor,
    w_msg: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    dt = torch.bfloat16 if h.is_cuda else h.dtype
    hf, mf = h.float(), m.float()
    nh = F.rms_norm(hf, (hf.shape[-1],), eps=eps).to(dt)
    nm = F.rms_norm(mf, (mf.shape[-1],), eps=eps).to(dt)
    g = F.linear(torch.cat([nh, nm], dim=-1), w_down.to(dt)).float()
    fg = torch.tanh(F.linear(g, w_forget.float()))
    mg = torch.tanh(F.linear(g, w_msg.float()))
    return (1.0 - fg) * hf + mg * mf


_MSG_GATE = _msg_gate_fn


class MessageGate(nn.Module):
    def __init__(self, hidden: int, gate_rank: int, eps: float):
        super().__init__()
        self.eps = eps
        self.down_proj = nn.Linear(2 * hidden, gate_rank, bias=False)
        self.forget_gate_proj = nn.Linear(gate_rank, hidden, bias=False)
        self.message_gate_proj = nn.Linear(gate_rank, hidden, bias=False)

    def forward(self, h: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        return _MSG_GATE(
            h, m, self.down_proj.weight, self.forget_gate_proj.weight, self.message_gate_proj.weight, self.eps
        )


# ------------------------------------------------------------------------------------------ Block pre/post & Decoder
def _sliding_attn_pre(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    wq: torch.Tensor,
    q_scale: torch.Tensor,
    wk: torch.Tensor,
    k_sconv_w: torch.Tensor,
    wv: torch.Tensor,
    v_sconv_w: torch.Tensor,
    ve: torch.Tensor | None,
    ve_gw: torch.Tensor | None,
    ve_gb: torch.Tensor | None,
    x0: torch.Tensor | None,
    lex_w: torch.Tensor | None,
    lex_g1d: torch.Tensor | None,
    lex_b1d: torch.Tensor | None,
    lex_gd: int,
    wsink: torch.Tensor,
    wrel: torch.Tensor,
    rel_scale: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    d_rel: int,
    qk_clip: float,
    rel_clip: float,
    eps: float,
    same_qkv_in: bool = False,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    dq = H * hd
    dkv = KV * hd
    drel = H * d_rel
    if same_qkv_in:
        if (H % 16) == 0:
            w_all = torch.cat((wq.to(dt), wk.to(dt), wv.to(dt), wrel.to(dt), wsink.to(dt)), dim=0)
            all_out = F.linear(q_in, w_all)
            sinks = all_out[:, dq + 2 * dkv + drel :].float()
        else:
            w_all = torch.cat((wq.to(dt), wk.to(dt), wv.to(dt), wrel.to(dt)), dim=0)
            all_out = F.linear(q_in, w_all)
            sinks = F.linear(q_in, wsink.to(dt)).float()
        q_raw = all_out[:, :dq].view(N, H, hd)
        kv_raw = all_out[:, dq : dq + 2 * dkv]
        rel_raw = all_out[:, dq + 2 * dkv : dq + 2 * dkv + drel].view(N, H, d_rel)
        q = scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip)
        has_ve = ve is not None and ve_gw is not None and ve_gb is not None
        has_lex = lex_w is not None and x0 is not None
        if (not has_ve) and (not has_lex):
            w_kv = torch.cat((k_sconv_w, v_sconv_w), dim=-1)
            kv_conv = static_sconv(kv_raw, w_kv, same1, same2, same3)
            k_conv = kv_conv[:, :dkv].view(N, KV, hd)
            v_conv = kv_conv[:, dkv:].view(N, KV, hd)
        else:
            k_raw = kv_raw[:, :dkv]
            v_raw = kv_raw[:, dkv:]
            k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
            if has_ve:
                g = 2.0 * torch.sigmoid(F.linear(v_in[:, :32], ve_gw.to(dt), ve_gb.to(dt)))
                v_raw = (v_raw.view(N, KV, hd) + g.unsqueeze(-1).to(dt) * ve.to(dt).view(N, KV, hd)).view(N, dkv)
            if has_lex:
                ve_x = F.linear(x0, lex_w.to(dt)).view(N, KV, hd)
                sig = torch.sigmoid(F.linear(v_in[:, :lex_gd].float(), lex_g1d.view(KV, lex_gd).float(), lex_b1d.float()))
                v_raw = (
                    (2.0 * (1.0 - sig)).to(dt).unsqueeze(-1) * v_raw.view(N, KV, hd)
                    + (2.0 * sig).to(dt).unsqueeze(-1) * ve_x
                ).reshape(N, dkv)
            v_conv = static_sconv(v_raw, v_sconv_w, same1, same2, same3).view(N, KV, hd)
        k = l2_clip(k_conv, qk_clip)
        v = unweighted_rms_norm_f32(v_conv, eps).to(dt)
        rel_states = scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip)
        return q, k, v, rel_states, sinks

    q_raw = F.linear(q_in, wq.to(dt)).view(N, H, hd)
    q = scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip)

    k_raw = F.linear(k_in, wk.to(dt))
    k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(dt))
    if ve is not None and ve_gw is not None and ve_gb is not None:
        g = 2.0 * torch.sigmoid(F.linear(v_in[:, :32], ve_gw.to(dt), ve_gb.to(dt)))
        v_raw = (v_raw.view(N, KV, hd) + g.unsqueeze(-1).to(dt) * ve.to(dt).view(N, KV, hd)).view(N, KV * hd)
    if lex_w is not None and x0 is not None:
        ve_x = F.linear(x0, lex_w.to(dt)).view(N, KV, hd)
        sig = torch.sigmoid(F.linear(v_in[:, :lex_gd].float(), lex_g1d.view(KV, lex_gd).float(), lex_b1d.float()))
        v_raw = (
            (2.0 * (1.0 - sig)).to(dt).unsqueeze(-1) * v_raw.view(N, KV, hd)
            + (2.0 * sig).to(dt).unsqueeze(-1) * ve_x
        ).reshape(N, KV * hd)
    v_conv = static_sconv(v_raw, v_sconv_w, same1, same2, same3).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(dt)

    sinks = F.linear(q_in, wsink.to(dt)).float()
    rel_raw = F.linear(q_in, wrel.to(dt)).view(N, H, d_rel)
    rel_states = scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip)
    return q, k, v, rel_states, sinks


def _full_attn_pre(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    wq: torch.Tensor,
    q_scale: torch.Tensor,
    wk: torch.Tensor,
    k_static_w: torch.Tensor,
    k_wproj: torch.Tensor,
    wv: torch.Tensor,
    v_static_w: torch.Tensor,
    v_wproj: torch.Tensor,
    ve: torch.Tensor | None,
    ve_gw: torch.Tensor | None,
    ve_gb: torch.Tensor | None,
    x0: torch.Tensor | None,
    lex_w: torch.Tensor | None,
    lex_g1d: torch.Tensor | None,
    lex_b1d: torch.Tensor | None,
    lex_gd: int,
    wsink: torch.Tensor,
    wrel: torch.Tensor,
    rel_scale: torch.Tensor,
    log_scale: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    d_rel: int,
    qk_clip: float,
    rel_clip: float,
    eps: float,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    ls = log_scale[:, None, None]
    dq = H * hd
    drel = H * d_rel
    if (H % 16) == 0:
        w_qrs = torch.cat((wq.to(dt), wrel.to(dt), wsink.to(dt)), dim=0)
        qrs_out = F.linear(q_in, w_qrs)
        sinks = qrs_out[:, dq + drel :].float()
    else:
        w_qrs = torch.cat((wq.to(dt), wrel.to(dt)), dim=0)
        qrs_out = F.linear(q_in, w_qrs)
        sinks = F.linear(q_in, wsink.to(dt)).float()
    q_raw = qrs_out[:, :dq].view(N, H, hd)
    rel_raw = qrs_out[:, dq : dq + drel].view(N, H, d_rel)
    q = (scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip).float() * ls).to(dt)

    k_raw = F.linear(k_in, wk.to(dt))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(dt))
    if ve is not None and ve_gw is not None and ve_gb is not None:
        g = 2.0 * torch.sigmoid(F.linear(v_in[:, :32], ve_gw.to(dt), ve_gb.to(dt)))
        v_raw = (v_raw.view(N, KV, hd) + g.unsqueeze(-1).to(dt) * ve.to(dt).view(N, KV, hd)).view(N, KV * hd)
    if lex_w is not None and x0 is not None:
        ve_x = F.linear(x0, lex_w.to(dt)).view(N, KV, hd)
        sig = torch.sigmoid(F.linear(v_in[:, :lex_gd].float(), lex_g1d.view(KV, lex_gd).float(), lex_b1d.float()))
        v_raw = (
            (2.0 * (1.0 - sig)).to(dt).unsqueeze(-1) * v_raw.view(N, KV, hd)
            + (2.0 * sig).to(dt).unsqueeze(-1) * ve_x
        ).reshape(N, KV * hd)
    v_conv = dynamic_sconv(v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(dt)

    rel_states = (scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip).float() * ls).to(dt)
    return q, k, v, rel_states, sinks


def _attn_out_and_sconv(
    attn_out: torch.Tensor,
    q_in: torch.Tensor,
    wo_gate: torch.Tensor,
    wo: torch.Tensor,
    pa_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    pa_scale: torch.Tensor | None = None,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(dt)).float())
    gated = (attn_out.reshape(N, -1).float() * gate).to(dt)
    proj = F.linear(gated, wo.to(dt))
    out_f32 = static_sconv(proj, pa_sconv_w, same1, same2, same3).float()
    return out_f32 * pa_scale.float() if pa_scale is not None else out_f32


def _mlp_and_sconv(
    mlp_in_f32: torch.Tensor,
    ln_w: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    pm_sconv_w: torch.Tensor,
    doc_start: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    eps: float,
    pm_scale: torch.Tensor | None = None,
    canon_d_gate: torch.Tensor | None = None,
    canon_d_up: torch.Tensor | None = None,
):
    dt = torch.bfloat16 if mlp_in_f32.is_cuda else mlp_in_f32.dtype
    h = rms_norm_f32(mlp_in_f32, ln_w, eps).to(dt)
    w_gu = torch.cat((wg.to(dt), wu.to(dt)), dim=0)
    gate_b, up_b = F.linear(h, w_gu).chunk(2, dim=-1)
    if canon_d_gate is not None:
        act = ICS.canond_swiglu(gate_b, up_b, canon_d_gate, canon_d_up, doc_start, gate_cap, up_cap)
    else:
        gate = gate_b.float()
        up = up_b.float()
        act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(dt)
    out = F.linear(act, wd.to(dt))
    out_f32 = static_sconv(out, pm_sconv_w, same1, same2, same3).float()
    return out_f32 * pm_scale.float() if pm_scale is not None else out_f32


def _hydra_post_fn(cat_f32: torch.Tensor, proj_w: torch.Tensor, eps: float, act_dt: torch.dtype) -> torch.Tensor:
    cat_n = unweighted_rms_norm_f32(cat_f32, eps).to(proj_w.dtype)
    return F.linear(cat_n, proj_w).to(act_dt)


_SLIDE_PRE = _sliding_attn_pre
_FULL_PRE = _full_attn_pre
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_and_sconv
_HYDRA_POST = _hydra_post_fn


def compile_inkling_blocks(**kw):
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE, _HYDRA_POST
    _SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _MLP_POST = torch.compile(_mlp_and_sconv, **kw)
    _MSG_GATE = torch.compile(_msg_gate_fn, **kw)
    _HYDRA_POST = torch.compile(_hydra_post_fn, **kw)


def uncompile_inkling_blocks():
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE, _HYDRA_POST
    _SLIDE_PRE = _sliding_attn_pre
    _FULL_PRE = _full_attn_pre
    _ATTN_POST = _attn_out_and_sconv
    _MLP_POST = _mlp_and_sconv
    _MSG_GATE = _msg_gate_fn
    _HYDRA_POST = _hydra_post_fn


class CanonicalHydraNGram(nn.Module):
    """Anti-memorizing Canonical-Surface `{2, 3}`-Gram Hydra hashed memory (`<eos>`-isolated, step-0 identity)."""

    PRIMES = (4093, 4091, 4079, 4073, 4057, 4051, 4049, 4027)
    M1 = (2654435761, 2246822519, 3266489917, 668265263, 374761393, 1597334677, 2971215073, 2147483647)
    M2 = (2246822519, 3266489917, 668265263, 2654435761, 2971215073, 2147483647, 374761393, 1597334677)
    M3 = (0, 0, 0, 0, 2654435761, 3266489917, 2246822519, 668265263)

    def __init__(
        self,
        vocab: int,
        hidden: int,
        head_dim: int = 64,
        drop: float = 0.10,
        eps: float = 1e-6,
        primes: tuple[int, ...] | list[int] | None = None,
    ):
        super().__init__()
        self.vocab = int(vocab)
        self.hidden = int(hidden)
        self.head_dim = int(head_dim)
        self.drop = max(0.0, float(drop))
        self.eps = float(eps)
        self.primes_tuple = tuple(int(p) for p in primes) if primes else self.PRIMES
        assert len(self.primes_tuple) == 8, f"Expected 8 Hydra primes, got {len(self.primes_tuple)}"
        offsets = []
        cur = 0
        for p in self.primes_tuple:
            offsets.append(cur)
            cur += p
        self.total_rows = cur
        self.register_buffer("canon_lut", torch.arange(self.vocab, dtype=torch.int32), persistent=True)
        self._offsets_tuple = tuple(offsets)
        self._init_hash_buffers(self.canon_lut.device)
        self.table = nn.Embedding(self.total_rows, self.head_dim)
        self.proj = nn.Linear(8 * self.head_dim, self.hidden, bias=False)
        self.gate = nn.Parameter(torch.zeros(self.hidden))

    def _init_hash_buffers(self, dev: torch.device):
        self.register_buffer("_primes", torch.tensor(self.primes_tuple, dtype=torch.int64, device=dev).view(1, 8), persistent=False)
        self.register_buffer("_offsets", torch.tensor(self._offsets_tuple, dtype=torch.int64, device=dev).view(1, 8), persistent=False)
        self.register_buffer("_m1", torch.tensor(self.M1, dtype=torch.int64, device=dev).view(1, 8), persistent=False)
        self.register_buffer("_m2", torch.tensor(self.M2, dtype=torch.int64, device=dev).view(1, 8), persistent=False)
        self.register_buffer("_m3", torch.tensor(self.M3, dtype=torch.int64, device=dev).view(1, 8), persistent=False)

    @torch.no_grad()
    def set_canon_lut(self, lut: torch.Tensor):
        n = min(self.vocab, int(lut.numel()))
        self.canon_lut[:n].copy_(lut[:n].to(device=self.canon_lut.device, dtype=torch.int32))

    def forward(self, ids: torch.Tensor, doc_start: torch.Tensor, act_dt: torch.dtype) -> torch.Tensor:
        N = ids.numel()
        if N <= 1:
            return torch.zeros((N, self.hidden), dtype=torch.float32, device=ids.device)
        if self._primes.device != ids.device:
            self._init_hash_buffers(ids.device)
        c0 = self.canon_lut.index_select(0, ids).to(torch.int64)
        pos = torch.arange(N, device=ids.device, dtype=torch.int32)
        has1 = pos > doc_start
        has2 = (pos - 1) > doc_start
        c1 = torch.where(has1, F.pad(c0[:-1], (1, 0)), 0)
        if N > 2:
            c2 = torch.where(has2, F.pad(c0[:-2], (2, 0)), 0)
        else:
            c2 = torch.zeros_like(c0)
        h = (
            (c0.unsqueeze(1) * self._m1)
            ^ (c1.unsqueeze(1) * self._m2)
            ^ (c2.unsqueeze(1) * self._m3)
        ) & 0x7FFFFFFFFFFFFFFF
        idx = torch.remainder(h, self._primes) + self._offsets
        e = self.table(idx)
        valid = torch.cat(
            (has1.unsqueeze(1).expand(N, 4), has2.unsqueeze(1).expand(N, 4)), dim=1
        ).unsqueeze(-1)
        e = e.masked_fill(~valid, 0.0).reshape(N, 8 * self.head_dim)
        if self.training and self.drop > 0.0:
            e = F.dropout(e, p=self.drop, training=True)
        w_dt = self.proj.weight.dtype
        e_norm = unweighted_rms_norm_f32(e, self.eps).to(w_dt)
        proj = F.linear(e_norm, self.proj.weight)
        proj_norm = unweighted_rms_norm_f32(proj, self.eps)
        return torch.tanh(self.gate.float()) * proj_norm


class HydraMSConvSource(nn.Module):
    """Fused `<eos>`-isolated `{4, 8, 12}`-tap multi-scale conv depth source prepended as `normed_blocks[0]`."""

    def __init__(self, hidden: int, eps: float = 1e-6):
        super().__init__()
        self.hidden = int(hidden)
        self.eps = float(eps)
        self.taps24 = nn.Parameter(torch.zeros(24, self.hidden))
        self.proj = nn.Linear(3 * self.hidden, self.hidden, bias=False)

    def forward(self, x0: torch.Tensor, doc_start: torch.Tensor, act_dt: torch.dtype) -> torch.Tensor:
        cat_f32 = IHM.hydra_msconv(x0, self.taps24, doc_start)
        return _HYDRA_POST(cat_f32, self.proj.weight, self.eps, act_dt)


def autotune_inkling_attn(device, H: int, KV: int, hd: int, d_rel: int, rel_ext: int, window: int, use_ddp: bool = False, rank: int = 0):
    """Return Group D's sm_90 spill-verified tile configuration (`FWD_TILE=(64,64,8,2)`, `BWD_TILE=(32,64,8,2)`)."""
    return {
        "fwd_tile": IAF.InklingAttnFused.FWD_TILE,
        "bwd_tile": IAF.InklingAttnFused.BWD_TILE,
        "n_slots": IAF.InklingAttnFused.N_SLOTS,
        "triton": bool(_HAS_TRITON and torch.device(device).type == "cuda"),
    }


class Block(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = int(c["hidden"]), int(c["heads"]), int(c["kv_heads"]), int(c["head_dim"]), int(c["inter"])
        d_rel, rel_ext, sconv = int(c["d_rel"]), int(c["rel_extent"]), int(c["sconv_kernel_size"])
        self.layer_idx = int(layer_idx)
        full_every = max(1, int(c.get("full_attn_every", 6)))
        full_off = int(c.get("full_attn_offset", -1))
        if full_off < 0:
            full_off = full_every - 1
        self.is_sliding = (layer_idx % full_every != full_off)
        self.is_loop_layer = (int(c["loop_num_passes"]) > 1) and (int(c["loop_start"]) <= layer_idx < int(c["loop_end"]))
        self.is_block_boundary = (layer_idx % int(c["n_layers_per_attn_res_block"]) == 0)
        self.reset_boundary = bool(c.get("reset_boundary", True))
        self.use_xsa_full = bool(c.get("use_xsa_full", False))
        self.use_canon_d = bool(c.get("use_canon_d", False))
        self.H, self.KV, self.hd, self.d_rel = H, KV, hd, d_rel
        self.window = int(c["sliding_window_size"])
        self.rel_ext = rel_ext
        self.fourier_rel_near = int(c.get("fourier_rel_near", 0))
        self.fourier_rel_freqs = int(c.get("fourier_rel_freqs", 0))
        self.qk_clip = float(c["qk_l2_clip_threshold"])
        self.rel_clip = float(c["rel_l2_clip_threshold"])
        self.gate_cap = float(c["mlp_gate_softcap"])
        self.up_cap = float(c["mlp_up_softcap"])
        self.eps = float(c["eps"])
        ve_map = c.get("ve_layer_map", [])
        self.ve_table_idx = int(ve_map[layer_idx]) if layer_idx < len(ve_map) else -1

        if layer_idx > 0 or bool(c.get("use_hydra_source", False)):
            if self.is_sliding:
                self.attn_res_query = nn.Parameter(torch.zeros(D))
            else:
                self.attn_res_query = nn.Parameter(torch.zeros(3, 1, D))
        else:
            self.register_parameter("attn_res_query", None)
        self.mlp_res_query = nn.Parameter(torch.zeros(D))

        if self.is_sliding:
            self.input_layernorm = nn.Parameter(torch.ones(D))
        else:
            self.q_input_layernorm = nn.Parameter(torch.ones(D))
            self.k_input_layernorm = nn.Parameter(torch.ones(D))
            self.v_input_layernorm = nn.Parameter(torch.ones(D))
        self.post_attention_layernorm = nn.Parameter(torch.ones(D))

        self.q_proj = nn.Linear(D, H * hd, bias=False)
        self.q_scale = nn.Parameter(torch.ones(H * hd))
        self.k_proj = nn.Linear(D, KV * hd, bias=False)
        self.v_proj = nn.Linear(D, KV * hd, bias=False)
        if self.is_sliding:
            self.k_sconv = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
            self.v_sconv = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
        else:
            self.k_sconv_static = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
            self.k_sconv_proj = nn.Linear(D, KV * sconv, bias=False)
            self.v_sconv_static = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
            self.v_sconv_proj = nn.Linear(D, KV * sconv, bias=False)
        if self.ve_table_idx >= 0:
            # Named `ve_gate` -> excluded from MuonH in optim_muonh.py so it stays in AdamW nodecay_params
            self.ve_gate = nn.Linear(32, KV, bias=True)
        else:
            self.ve_gate = None

        self.lexmix_gd = int(c.get("lexmix_gate_dim", 32))
        self.lexmix_gate_bias = float(c.get("lexmix_gate_bias", -1.5))
        if bool(c.get("use_boundary_lexmix", True)) and ((layer_idx + 1) % 3 == 0):
            # BoundaryLexMixV (sr-46, nanotb/351): 2D `lexmix_v_proj` routes to sphere-retracted MuonH;
            # 1D `lexmix_gate_1d` and `lexmix_bias_1d` route to AdamW nodecay_params.
            self.lexmix_v_proj = nn.Linear(D, KV * hd, bias=False)
            self.lexmix_gate_1d = nn.Parameter(torch.zeros(KV * self.lexmix_gd))
            self.lexmix_bias_1d = nn.Parameter(torch.full((KV,), self.lexmix_gate_bias))
        else:
            self.lexmix_v_proj = None
            self.register_parameter("lexmix_gate_1d", None)
            self.register_parameter("lexmix_bias_1d", None)

        self.o_gate_proj = nn.Linear(D, H * hd, bias=False)
        self.o_proj = nn.Linear(H * hd, D, bias=False)
        self.sink_proj = nn.Linear(D, H, bias=False)
        self.rel_linear = nn.Linear(D, H * d_rel, bias=False)
        self.rel_scale = nn.Parameter(torch.ones(H * d_rel))
        self.rel_proj = nn.Linear(d_rel, rel_ext, bias=False)

        self.post_attn_sconv = nn.Parameter(torch.zeros(sconv, 1, D))
        self.post_mlp_sconv = nn.Parameter(torch.zeros(sconv, 1, D))
        if bool(c.get("sublayer_scale", False)):
            self.post_attn_scale = nn.Parameter(torch.full((D,), float(c.get("post_attn_scale_init", 2.0))))
            self.post_mlp_scale = nn.Parameter(torch.full((D,), float(c.get("post_mlp_scale_init", 0.5))))
        else:
            self.register_parameter("post_attn_scale", None)
            self.register_parameter("post_mlp_scale", None)

        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)
        if self.use_canon_d:
            self.canon_d_gate = nn.Parameter(torch.zeros(sconv, 1, I))
            self.canon_d_up = nn.Parameter(torch.zeros(sconv, 1, I))
        else:
            self.register_parameter("canon_d_gate", None)
            self.register_parameter("canon_d_up", None)

        if self.is_loop_layer:
            self.q_msg_gate = MessageGate(D, int(c["loop_gate_rank"]), self.eps)
            self.k_msg_gate = MessageGate(D, int(c["loop_gate_rank"]), self.eps)
            self.v_msg_gate = MessageGate(D, int(c["loop_gate_rank"]), self.eps)
            self.mlp_msg_gate = MessageGate(D, int(c["loop_gate_rank"]), self.eps)

    def _pre(self, hidden_states: torch.Tensor, normed_blocks: list[torch.Tensor], messages, ve, meta):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_slide, bounds_full, x0 = meta
        dtype = hidden_states.dtype
        ve_gw = self.ve_gate.weight if (ve is not None and self.ve_gate is not None) else None
        ve_gb = self.ve_gate.bias if (ve is not None and self.ve_gate is not None) else None
        lex_w = self.lexmix_v_proj.weight if self.lexmix_v_proj is not None else None
        lex_g1d = self.lexmix_gate_1d
        lex_b1d = self.lexmix_bias_1d

        if self.is_sliding:
            h_in = hidden_states if self.attn_res_query is None else _BLOCK_AR(
                normed_blocks, hidden_states, self.attn_res_query, self.eps
            )
            if messages is None:
                q_in = k_in = v_in = rms_norm_f32(h_in, self.input_layernorm, self.eps).to(dtype)
            else:
                qm, km, vm, mm = messages
                q_in = rms_norm_f32(self.q_msg_gate(h_in, qm), self.input_layernorm, self.eps).to(dtype)
                k_in = rms_norm_f32(self.k_msg_gate(h_in, km), self.input_layernorm, self.eps).to(dtype)
                v_in = rms_norm_f32(self.v_msg_gate(h_in, vm), self.input_layernorm, self.eps).to(dtype)
            q, k, v, rel_states, sinks = _SLIDE_PRE(
                q_in, k_in, v_in,
                self.q_proj.weight, self.q_scale,
                self.k_proj.weight, self.k_sconv,
                self.v_proj.weight, self.v_sconv,
                ve, ve_gw, ve_gb,
                x0, lex_w, lex_g1d, lex_b1d, self.lexmix_gd,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                same1, same2, same3,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
                messages is None,
            )
        else:
            if self.attn_res_query is None:
                qh = kh = vh = hidden_states
            else:
                qh, kh, vh = _BLOCK_AR(normed_blocks, hidden_states, self.attn_res_query, self.eps)
            if messages is not None:
                qm, km, vm, mm = messages
                qh = self.q_msg_gate(qh, qm)
                kh = self.k_msg_gate(kh, km)
                vh = self.v_msg_gate(vh, vm)
            q_in = rms_norm_f32(qh, self.q_input_layernorm, self.eps).to(dtype)
            k_in = rms_norm_f32(kh, self.k_input_layernorm, self.eps).to(dtype)
            v_in = rms_norm_f32(vh, self.v_input_layernorm, self.eps).to(dtype)
            q, k, v, rel_states, sinks = _FULL_PRE(
                q_in, k_in, v_in,
                self.q_proj.weight, self.q_scale,
                self.k_proj.weight, self.k_sconv_static, self.k_sconv_proj.weight,
                self.v_proj.weight, self.v_sconv_static, self.v_sconv_proj.weight,
                ve, ve_gw, ve_gb,
                x0, lex_w, lex_g1d, lex_b1d, self.lexmix_gd,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                log_scale, same1, same2, same3,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
            )
        return q, k, v, rel_states, sinks, q_in

    def _attn(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, rel_states: torch.Tensor, sinks: torch.Tensor, meta):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_slide, bounds_full, _x0 = meta
        visit_bounds = bounds_slide if self.is_sliding else bounds_full
        if self.fourier_rel_near > 0 and self.fourier_rel_freqs > 0 and IAF_FOURIER is not None:
            if IAF_FOURIER._HAS_TRITON and q.is_cuda:
                out = IAF_FOURIER.inkling_attn_fourier(
                    q, k, v, rel_states, self.rel_proj.weight, sinks,
                    doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
                    self.fourier_rel_near, self.fourier_rel_freqs,
                )
            else:
                w_rel = IAF_FOURIER.projected_rel_proj(
                    self.rel_proj.weight, self.fourier_rel_near, self.fourier_rel_freqs
                )
                out = inkling_attn_ref(
                    q, k, v, rel_states, w_rel, sinks,
                    cu_seqlens, self.is_sliding, self.window, self.rel_ext,
                )
        elif IAF._HAS_TRITON and q.is_cuda:
            out = IAF.inkling_attn_fused(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                doc_start, doc_end, self.is_sliding, self.window, self.rel_ext, bounds=visit_bounds,
            )
        else:
            out = inkling_attn_ref(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                cu_seqlens, self.is_sliding, self.window, self.rel_ext,
            )
        if self.use_xsa_full and (not self.is_sliding):
            # Exclusive Self-Attention (arXiv:2603.09078): v is unweighted_rms_norm_f32 -> ||v||_2^2 == hd
            g = self.H // self.KV
            ao_f = out.float().view(-1, self.KV, g, self.hd)
            v_f = v.float().unsqueeze(2)
            dot = (ao_f * v_f).sum(dim=-1, keepdim=True) / float(self.hd)
            out = (ao_f - dot * v_f).view_as(out).to(out.dtype)
        return out

    def _post(
        self,
        attn_out: torch.Tensor,
        q_in: torch.Tensor,
        hidden_states: torch.Tensor,
        normed_blocks: list[torch.Tensor],
        messages,
        meta,
    ):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_slide, bounds_full, _x0 = meta
        dtype = hidden_states.dtype
        block_residual = hidden_states
        a_f32 = _ATTN_POST(
            attn_out, q_in, self.o_gate_proj.weight, self.o_proj.weight,
            self.post_attn_sconv, same1, same2, same3, self.post_attn_scale,
        )
        if self.is_block_boundary:
            normed_br = unweighted_rms_norm_f32(block_residual, self.eps).to(dtype)
            if self.reset_boundary:
                mlp_blocks = [*normed_blocks, normed_br]
                residual = a_f32
            else:
                mlp_blocks = normed_blocks
                residual = block_residual.float() + a_f32
        else:
            normed_br = None
            mlp_blocks = normed_blocks
            residual = block_residual.float() + a_f32

        m_in = _BLOCK_AR(mlp_blocks, residual, self.mlp_res_query, self.eps)
        if messages is not None:
            m_in = self.mlp_msg_gate(m_in, messages[3])
        m_f32 = _MLP_POST(
            m_in, self.post_attention_layernorm,
            self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
            self.post_mlp_sconv, doc_start, same1, same2, same3, self.gate_cap, self.up_cap, self.eps,
            self.post_mlp_scale, self.canon_d_gate, self.canon_d_up,
        )
        return (residual + m_f32).to(dtype), normed_br

    def forward(self, hidden_states: torch.Tensor, normed_blocks: list[torch.Tensor], messages, ve, meta):
        q, k, v, rel_states, sinks, q_in = self._pre(hidden_states, normed_blocks, messages, ve, meta)
        attn_out = self._attn(q, k, v, rel_states, sinks, meta)
        return self._post(attn_out, q_in, hidden_states, normed_blocks, messages, meta)

    def forward_pre_ckpt(self, hidden_states: torch.Tensor, normed_blocks: list[torch.Tensor], messages, ve, meta):
        """sr-55 selective ckpt: checkpoint(_pre) only -> _attn -> _post (cuts 84.3% replay GEMM FLOPs vs full split_ckpt)."""
        q, k, v, rel_states, sinks, q_in = grad_ckpt(
            self._pre, hidden_states, normed_blocks, messages, ve, meta, use_reentrant=False
        )
        attn_out = self._attn(q, k, v, rel_states, sinks, meta)
        return self._post(attn_out, q_in, hidden_states, normed_blocks, messages, meta)

    def forward_split_ckpt(self, hidden_states: torch.Tensor, normed_blocks: list[torch.Tensor], messages, ve, meta):
        """sr-71/d-inkling-ckpt: checkpoint(_pre) -> _attn (kept, 24 calls vs 42) -> checkpoint(_post)."""
        q, k, v, rel_states, sinks, q_in = grad_ckpt(
            self._pre, hidden_states, normed_blocks, messages, ve, meta, use_reentrant=False
        )
        attn_out = self._attn(q, k, v, rel_states, sinks, meta)
        return grad_ckpt(
            self._post, attn_out, q_in, hidden_states, normed_blocks, messages, meta, use_reentrant=False
        )


class Inkling2Mini(nn.Module):
    def __init__(self, c=DEFAULT_INKLING_CONFIG):
        super().__init__()
        self.c = dict(DEFAULT_INKLING_CONFIG)
        self.c.update(c)
        self.c["arch"] = "inkling2"
        assert self.c["loop_num_passes"] >= 1
        if int(self.c["loop_num_passes"]) > 1:
            assert self.c["loop_start"] > 0 and self.c["loop_start"] % self.c["n_layers_per_attn_res_block"] == 0
            assert self.c["loop_end"] % self.c["n_layers_per_attn_res_block"] == 0

        V = int(self.c["vocab"])
        D = int(self.c["hidden"])
        L = int(self.c["layers"])
        KV = int(self.c["kv_heads"])
        hd = int(self.c["head_dim"])
        num_loop = max(0, int(self.c["loop_end"]) - int(self.c["loop_start"]))

        num_ve_tables = int(self.c.get("num_ve_tables", 0))
        if "ve_layer_map" not in self.c:
            if num_ve_tables > 0:
                self.c["ve_layer_map"] = [-1] + [(l - 1) % num_ve_tables for l in range(1, L)]
            else:
                self.c["ve_layer_map"] = [-1] * L

        self.logit_softcap = False
        self.emb_dropout = float(self.c.get("emb_dropout", 0.0))
        self.neftune_eta = float(self.c.get("neftune_eta", 0.0))
        self.surface_rows = None
        self.head_surface_rows = None

        self.embed = nn.Embedding(V, D)
        self.embed_norm = nn.Parameter(torch.ones(D))
        if bool(self.c.get("use_smear", True)):
            self.smear_proj = nn.Parameter(torch.empty(1, D))
            self.smear_bias = nn.Parameter(torch.full((1,), -2.0))
        else:
            self.register_parameter("smear_proj", None)
            self.register_parameter("smear_bias", None)
        if bool(self.c.get("use_hydra", False)):
            self.hydra = CanonicalHydraNGram(
                V, D,
                head_dim=int(self.c.get("hydra_dim", 64)),
                drop=float(self.c.get("hydra_drop", 0.10)),
                eps=float(self.c["eps"]),
                primes=self.c.get("hydra_primes", None),
            )
        else:
            self.hydra = None
        if bool(self.c.get("use_hydra_source", False)):
            self.hydra_source = HydraMSConvSource(D, eps=float(self.c["eps"]))
        else:
            self.hydra_source = None
        if num_ve_tables > 0:
            self.ve_embeds = nn.ModuleList([nn.Embedding(V, KV * hd) for _ in range(num_ve_tables)])
        else:
            self.ve_embeds = None

        self.layers = nn.ModuleList([Block(self.c, i) for i in range(L)])
        if int(self.c["loop_num_passes"]) > 1 and num_loop > 0:
            self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
        else:
            self.register_parameter("message_queries", None)
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, V, bias=False)
        if bool(self.c.get("use_head_bias", False)):
            if bool(self.c.get("learn_head_bias", False)):
                self.head_bias = nn.Parameter(torch.zeros(V, dtype=torch.float32))
            else:
                self.register_buffer("head_bias", torch.zeros(V, dtype=torch.float32), persistent=True)
        else:
            self.register_buffer("head_bias", None, persistent=False)
        self.ckpt_mode = str(self.c.get("ckpt_mode", "split_mid" if bool(self.c.get("checkpoint_loop", True)) else "none"))

    def embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        rows = getattr(self, "surface_rows", None)
        if rows is None:
            return self.embed(ids)
        w = self.embed.weight
        d = w.shape[1]
        cuts = (0, d // 2, (3 * d) // 4, (7 * d) // 8, d)
        maps = (ids, *rows[ids].unbind(-1))
        return torch.cat([F.embedding(x, w[:, a:b]) for x, a, b in zip(maps, cuts, cuts[1:])], dim=-1)

    @torch.no_grad()
    def fold_surface_rows(self):
        import lexical as LEX
        if getattr(self, "surface_rows", None) is not None:
            LEX.fold_surface_rows_(self.embed.weight, self.surface_rows)
            self.surface_rows = None
        if getattr(self, "head_surface_rows", None) is not None:
            LEX.fold_surface_rows_(self.lm_head.weight, self.head_surface_rows)
            self.head_surface_rows = None

    @torch.no_grad()
    def reset_parameters(self, seed: int):
        self.init_weights(seed)

    @torch.no_grad()
    def init_weights(self, seed: int):
        g = torch.Generator(device=self.embed.weight.device).manual_seed(int(seed))

        def tn(shape):
            t = torch.empty(shape, device=self.embed.weight.device)
            return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)

        D = int(self.c["hidden"])
        sconv_std = float(self.c.get("sconv_init_std", 0.02))
        z = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z / D)
        if bool(self.c.get("indep_head", False)):
            self.lm_head.weight.copy_(tn(self.lm_head.weight.shape) / math.sqrt(D))
        else:
            self.lm_head.weight.copy_(z / math.sqrt(D))
        if self.ve_embeds is not None:
            ve_std = 0.25 / math.sqrt(D)
            for ve_tab in self.ve_embeds:
                ve_tab.weight.copy_(tn(ve_tab.weight.shape) * ve_std)

        self.embed_norm.fill_(1.0)
        if self.smear_proj is not None:
            self.smear_proj.copy_(tn(self.smear_proj.shape) * sconv_std)
            self.smear_bias.fill_(-2.0)
        if self.hydra is not None:
            self.hydra.table.weight.copy_(tn(self.hydra.table.weight.shape) * 0.02)
            self.hydra.proj.weight.copy_(
                tn(self.hydra.proj.weight.shape) / math.sqrt(self.hydra.proj.weight.shape[1])
            )
            self.hydra.gate.zero_()
        if self.hydra_source is not None:
            hs_std = float(self.c.get("hydra_source_init_std", 0.02))
            self.hydra_source.taps24.copy_(tn(self.hydra_source.taps24.shape) * hs_std)
            self.hydra_source.proj.weight.copy_(
                tn(self.hydra_source.proj.weight.shape) / math.sqrt(self.hydra_source.proj.weight.shape[1])
            )
        self.norm.fill_(1.0)
        self.final_input_query.zero_()
        if self.message_queries is not None:
            self.message_queries.zero_()

        down_r_scale = float(self.c.get("mlp_down_radius_scale", 1.0))
        for blk in self.layers:
            for m in blk.modules():
                if isinstance(m, nn.Linear) and m is not blk.ve_gate:
                    m.weight.copy_(tn(m.weight.shape) / math.sqrt(m.weight.shape[1]))
            if down_r_scale != 1.0:
                blk.down_proj.weight.mul_(down_r_scale)
            if blk.canon_d_gate is not None:
                blk.canon_d_gate.zero_()
                blk.canon_d_up.zero_()
            if blk.ve_gate is not None:
                blk.ve_gate.weight.zero_()
                blk.ve_gate.bias.fill_(-2.2)
            if blk.lexmix_gate_1d is not None:
                blk.lexmix_gate_1d.zero_()
                blk.lexmix_bias_1d.fill_(blk.lexmix_gate_bias)
            if blk.attn_res_query is not None:
                blk.attn_res_query.zero_()
            blk.mlp_res_query.zero_()
            if blk.is_sliding:
                blk.input_layernorm.fill_(1.0)
                blk.k_sconv.copy_(tn(blk.k_sconv.shape) * sconv_std)
                blk.v_sconv.copy_(tn(blk.v_sconv.shape) * sconv_std)
            else:
                blk.q_input_layernorm.fill_(1.0)
                blk.k_input_layernorm.fill_(1.0)
                blk.v_input_layernorm.fill_(1.0)
                blk.k_sconv_static.zero_()
                blk.v_sconv_static.zero_()
            blk.post_attention_layernorm.fill_(1.0)
            blk.q_scale.fill_(1.0)
            blk.rel_scale.fill_(1.0)
            blk.post_attn_sconv.copy_(tn(blk.post_attn_sconv.shape) * sconv_std)
            blk.post_mlp_sconv.copy_(tn(blk.post_mlp_sconv.shape) * sconv_std)
            if blk.post_attn_scale is not None:
                blk.post_attn_scale.fill_(float(self.c.get("post_attn_scale_init", 2.0)))
            if blk.post_mlp_scale is not None:
                blk.post_mlp_scale.fill_(float(self.c.get("post_mlp_scale_init", 0.5)))

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes: int | None = None):
        """ids [N] (flattened windows) -> final-normed hidden states [N, D] in bf16 (CUDA) or fp32 (CPU)."""
        N = ids.numel()
        act_dt = torch.bfloat16 if ids.is_cuda else torch.float32
        if N == 0:
            return torch.empty((0, int(self.c["hidden"])), dtype=act_dt, device=ids.device)
        n_passes = int(self.c["loop_num_passes"]) if num_passes is None else int(num_passes)
        eps = float(self.c["eps"])
        doc_start, doc_end, log_scale, same1, same2, same3 = build_doc_meta(
            cu_seqlens, N, int(self.c["log_scaling_n_floor"]), float(self.c["log_scaling_alpha"])
        )

        use_fourier = (
            int(self.c.get("fourier_rel_near", 0)) > 0
            and int(self.c.get("fourier_rel_freqs", 0)) > 0
            and IAF_FOURIER is not None
        )
        if use_fourier:
            doc_start._split_band_pack = {}
        need_bwd = torch.is_grad_enabled()
        if (not use_fourier) and IAF._HAS_TRITON and ids.is_cuda:
            win = int(self.c["sliding_window_size"])
            rel_ext = int(self.c["rel_extent"])
            bounds_slide = IAF.build_visit_bounds(doc_start, doc_end, N, True, win, need_bwd=need_bwd, rel_ext=rel_ext)
            bounds_full = IAF.build_visit_bounds(
                doc_start, doc_end, N, False, win, need_bwd=need_bwd, rel_ext=rel_ext,
                reuse_near=bounds_slide if win == rel_ext else None,
            )
        else:
            bounds_slide = bounds_full = None

        raw_emb = self.embed_tokens(ids)
        if self.training and self.neftune_eta > 0.0:
            rms = raw_emb.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
            noise = torch.empty(raw_emb.shape, dtype=torch.float32, device=raw_emb.device).uniform_(-1.0, 1.0)
            raw_emb = raw_emb.float() + noise * (self.neftune_eta * rms)
        if self.training and self.emb_dropout > 0.0:
            raw_emb = F.dropout(raw_emb, p=self.emb_dropout, training=True)
        hidden_states = rms_norm(raw_emb, self.embed_norm, eps).to(act_dt)
        if self.smear_proj is not None and N > 0:
            has_prev = F.pad(same1, (0, 0, 1, 0)) if N > 1 else hidden_states.new_zeros((N, 1), dtype=torch.float32)
            g_sm = (
                0.20
                * torch.sigmoid(F.linear(hidden_states, self.smear_proj.to(act_dt)).float() + self.smear_bias.float())
                * has_prev
            )
            prev_h = F.pad(hidden_states[:-1].float() * same1, (0, 0, 1, 0)) if N > 1 else hidden_states.float()
            hidden_states = ((1.0 - g_sm) * hidden_states.float() + g_sm * prev_h).to(act_dt)
        if self.hydra is not None and N > 1:
            hidden_states = (hidden_states.float() + self.hydra(ids, doc_start, act_dt)).to(act_dt)

        x0 = hidden_states
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_slide, bounds_full, x0)

        ve_cache = None
        if self.ve_embeds is not None:
            ve_cache = []
            for ve_tab in self.ve_embeds:
                v_e = ve_tab(ids).to(act_dt)
                if self.training and self.emb_dropout > 0.0:
                    v_e = F.dropout(v_e, p=self.emb_dropout, training=True)
                ve_cache.append(v_e)

        normed_blocks: list[torch.Tensor] = (
            [self.hydra_source(x0, doc_start, act_dt)] if self.hydra_source is not None else []
        )
        use_ckpt = torch.is_grad_enabled() and bool(self.c.get("checkpoint_loop", True))
        use_split_ckpt = use_ckpt and bool(self.c.get("split_ckpt_loop", True))

        if n_passes == 1:
            L = len(self.layers)
            cmode = str(getattr(self, "ckpt_mode", "split_mid")) if torch.is_grad_enabled() else "none"
            if not bool(self.c.get("checkpoint_loop", True)) and cmode == "split_mid":
                cmode = "none"
            ckpt_lo = 3
            ckpt_hi = max(ckpt_lo, L - 3)
            for li, blk in enumerate(self.layers):
                ve_l = ve_cache[blk.ve_table_idx] if (ve_cache is not None and blk.ve_table_idx >= 0) else None
                if cmode == "none":
                    new_h, nbr = blk(hidden_states, normed_blocks, None, ve_l, meta)
                elif cmode == "pre_only":
                    new_h, nbr = blk.forward_pre_ckpt(hidden_states, normed_blocks, None, ve_l, meta)
                elif cmode == "split_half":
                    if (li % 2) == 1:
                        new_h, nbr = blk.forward_split_ckpt(hidden_states, normed_blocks, None, ve_l, meta)
                    else:
                        new_h, nbr = blk(hidden_states, normed_blocks, None, ve_l, meta)
                elif cmode == "split_all":
                    new_h, nbr = blk.forward_split_ckpt(hidden_states, normed_blocks, None, ve_l, meta)
                elif ckpt_lo <= li < ckpt_hi:
                    if use_split_ckpt:
                        new_h, nbr = blk.forward_split_ckpt(hidden_states, normed_blocks, None, ve_l, meta)
                    else:
                        new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, None, ve_l, meta, use_reentrant=False)
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, None, ve_l, meta)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h
        else:
            loop_start, loop_end = int(self.c["loop_start"]), int(self.c["loop_end"])

            # Prelude layers (executed once)
            for blk in self.layers[:loop_start]:
                ve_l = ve_cache[blk.ve_table_idx] if (ve_cache is not None and blk.ve_table_idx >= 0) else None
                new_h, nbr = blk(hidden_states, normed_blocks, None, ve_l, meta)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

            pre_loop_hidden = hidden_states
            pre_loop_blocks = list(normed_blocks)
            num_pre_loop_blocks = len(pre_loop_blocks)

            # First pass over looped core layers
            for blk in self.layers[loop_start:loop_end]:
                ve_l = ve_cache[blk.ve_table_idx] if (ve_cache is not None and blk.ve_table_idx >= 0) else None
                if use_split_ckpt:
                    new_h, nbr = blk.forward_split_ckpt(hidden_states, normed_blocks, None, ve_l, meta)
                elif use_ckpt:
                    new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, None, ve_l, meta, use_reentrant=False)
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, None, ve_l, meta)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

            # Subsequent passes restart from prelude output and receive cross-pass messages from previous pass
            for _ in range(1, n_passes):
                prev_blocks = normed_blocks[num_pre_loop_blocks + 1:]
                prev_hidden = hidden_states
                hidden_states = pre_loop_hidden
                normed_blocks = list(pre_loop_blocks)
                all_msgs = message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps)
                for li, blk in enumerate(self.layers[loop_start:loop_end]):
                    ve_l = ve_cache[blk.ve_table_idx] if (ve_cache is not None and blk.ve_table_idx >= 0) else None
                    msgs_i = all_msgs[li].unbind(0)
                    if use_split_ckpt:
                        new_h, nbr = blk.forward_split_ckpt(hidden_states, normed_blocks, msgs_i, ve_l, meta)
                    elif use_ckpt:
                        new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, msgs_i, ve_l, meta, use_reentrant=False)
                    else:
                        new_h, nbr = blk(hidden_states, normed_blocks, msgs_i, ve_l, meta)
                    if nbr is not None:
                        normed_blocks = [*normed_blocks, nbr]
                    hidden_states = new_h

            # Post-loop layers (executed once)
            for blk in self.layers[loop_end:]:
                ve_l = ve_cache[blk.ve_table_idx] if (ve_cache is not None and blk.ve_table_idx >= 0) else None
                new_h, nbr = blk(hidden_states, normed_blocks, None, ve_l, meta)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

        final_h = _BLOCK_AR(normed_blocks, hidden_states, self.final_input_query, eps)
        return rms_norm_f32(final_h, self.norm, eps).to(act_dt)
