"""Qwen3 130M, a PyTorch port of the Levanter/JAX recipe (experiments/references/cluster_muonh_qwen3_scaling.py, SIZE=130m).

Architecture (levanter.models.qwen.Qwen3Config = LlamaConfig + QK norm, with hybrid_norm=True):
  embed -> 6 x [x + post_attn_norm(attn(input_norm(x))) + post_mlp_norm(mlp(post_attention_norm(x)))] -> norm -> lm_head
  hidden 512, MLP 1792 (SwiGLU), 8 heads = 8 KV heads, head_dim 64, RMSNorm eps 1e-5 with weight (also on q and k per head),
  RoPE theta 500000 (rotate-half, positions 0..T-1 inside each window), no biases, untied lm_head, vocab 128256.
  Attention is causal and restricted to the same document: a new document starts after every EOS (128001), as Levanter's
  eos-cumsum segment ids. Init: haliax truncated normal (-3, 3) x 1/sqrt(fan_in) for Linear, x 1/hidden for the embedding;
  the embedding and lm_head share one draw (Levanter passes the same key to both).

Spec 8.2 interface: load(out_dir, device) -> M with tokenize / detokenize / bos_id / context / logits.
"""
import json
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

BOS_ID, EOS_ID = 128000, 128001
CONFIG = dict(vocab=128256, hidden=512, inter=1792, layers=6, heads=8, kv_heads=8, head_dim=64, rope_theta=500000.0,
              eps=1e-5, seq_len=32768)

_FA3 = None


def fa3():
    global _FA3
    if _FA3 is None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from kernels import get_kernel
        _FA3 = get_kernel("kernels-community/flash-attn3", version=1)
    return _FA3


def rms_norm(x, w, eps):
    # haliax RmsNorm normalizes in f32; here the weight is applied in f32 too, then cast to the input dtype (applying it
    # in bf16 gave a few NaN elements in the compiled weight gradients)
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w, eps=eps).to(x.dtype)


def rope_tables(T, head_dim, theta, device):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    freqs = torch.outer(torch.arange(T, device=device, dtype=torch.float32), inv_freq)
    emb = torch.cat([freqs, freqs], -1)
    return emb.cos(), emb.sin()   # [T, head_dim] f32


def apply_rope(x, cos, sin):
    # x [N, H, D] (N tokens), cos/sin [N, D]
    d = x.shape[-1] // 2
    xf = x.float()
    rot = torch.cat([-xf[..., d:], xf[..., :d]], -1)
    return (xf * cos[:, None] + rot * sin[:, None]).to(x.dtype)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        self.H, self.KV, self.hd, self.eps = H, KV, hd, c["eps"]
        self.q_proj = nn.Linear(D, H * hd, bias=False)
        self.k_proj = nn.Linear(D, KV * hd, bias=False)
        self.v_proj = nn.Linear(D, KV * hd, bias=False)
        self.o_proj = nn.Linear(H * hd, D, bias=False)
        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)
        self.input_layernorm = nn.Parameter(torch.ones(D))
        self.post_attn_layernorm = nn.Parameter(torch.ones(D))
        self.post_attention_layernorm = nn.Parameter(torch.ones(D))
        self.post_mlp_layernorm = nn.Parameter(torch.ones(D))
        self.ktaps = nn.Parameter(torch.zeros(3 * KV * hd))
        self.vtaps = nn.Parameter(torch.zeros(3 * KV * hd))
        self.q_norm = nn.Parameter(torch.ones(hd))
        self.k_norm = nn.Parameter(torch.ones(hd))

    def forward(self, x, cos, sin, cu_seqlens, max_seqlen):
        # x [N, D] bf16 (all windows of this rank flattened); cu_seqlens [S+1] int32 document boundaries
        q, k, v = _PRE(x, self.input_layernorm, self.q_proj.weight, self.k_proj.weight, self.v_proj.weight,
                       self.q_norm, self.k_norm, cos, sin, self.H, self.KV, self.hd, self.eps, cu_seqlens, self.ktaps, self.vtaps)
        if x.is_cuda:
            o = fa3().flash_attn_varlen_func(q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, causal=True)
            if isinstance(o, tuple):
                o = o[0]
        else:  # exact per-document CPU reference for preflight
            cuts = cu_seqlens.tolist()
            o = torch.cat([F.scaled_dot_product_attention(q[a:b].transpose(0,1), k[a:b].transpose(0,1),
                           v[a:b].transpose(0,1), is_causal=True).transpose(0,1) for a,b in zip(cuts,cuts[1:])])
        return _POST(x, o, self.o_proj.weight, self.post_attn_layernorm, self.post_attention_layernorm,
                     self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight, self.post_mlp_layernorm, self.eps,
                     getattr(self,"late_gate",None), self.input_layernorm)


def local_mix(x, taps, pos, doc):
    out = x.float()
    for lag, w in enumerate(taps.view(3, *x.shape[1:]).unbind(), 1):
        prev = (pos - lag).clamp_min(0)
        keep = (pos >= lag) & (doc == doc[prev])
        out = out + x[prev].float() * w * keep[:, None, None]
    return out.to(x.dtype)


def block_pre(x, ln, wq, wk, wv, qn, kn, cos, sin, H: int, KV: int, hd: int, eps: float, cu, ktaps, vtaps):
    N = x.shape[0]
    h = rms_norm(x, ln, eps).to(torch.bfloat16)
    q = F.linear(h, wq.to(torch.bfloat16)).view(N, H, hd)
    k = F.linear(h, wk.to(torch.bfloat16)).view(N, KV, hd)
    v = F.linear(h, wv.to(torch.bfloat16)).view(N, KV, hd)
    pos = torch.arange(N, device=x.device)
    doc = torch.bucketize(pos, cu[1:].long(), right=True)
    k = local_mix(k, ktaps, pos, doc)
    v = local_mix(v, vtaps, pos, doc)
    q = apply_rope(rms_norm(q, qn, eps), cos, sin)
    k = apply_rope(rms_norm(k, kn, eps), cos, sin)
    return q, k, v


def block_post(x, o, wo, ln_pa, ln_pre_mlp, wg, wu, wd, ln_pm, eps: float, late_gate=None, ln_input=None):
    N = x.shape[0]
    a = F.linear(o.reshape(N, -1), wo.to(torch.bfloat16))
    h = rms_norm(x, ln_pre_mlp, eps)
    a = rms_norm(a, ln_pa, eps)
    if late_gate is not None:
        qin = rms_norm(x, ln_input, eps)
        gain = 2 * torch.sigmoid(F.linear(qin, late_gate[None].to(qin.dtype)).float())
        a = a * gain.to(a.dtype)
    x = x + a
    m = F.linear(F.silu(F.linear(h, wg.to(torch.bfloat16))) * F.linear(h, wu.to(torch.bfloat16)), wd.to(torch.bfloat16))
    return x + rms_norm(m, ln_pm, eps)


_PRE, _POST = block_pre, block_post


def compile_blocks(**kw):
    """torch.compile the dense parts of a block (attention stays eager: its cu_seqlens length varies per batch)."""
    global _PRE, _POST
    _PRE, _POST = torch.compile(block_pre, **kw), torch.compile(block_post, **kw)


class Qwen3(nn.Module):
    def __init__(self, c=CONFIG):
        super().__init__()
        self.c = dict(c)
        self.embed = nn.Embedding(c["vocab"], c["hidden"])
        self.layers = nn.ModuleList([Block(c) for _ in range(c["layers"])])
        for blk in self.layers[1:]:
            blk.late_gate = nn.Parameter(torch.zeros(c["hidden"]))
        self.norm = nn.Parameter(torch.ones(c["hidden"]))
        self.lm_head = nn.Linear(c["hidden"], c["vocab"], bias=False)

    @torch.no_grad()
    def init_weights(self, seed):
        g = torch.Generator(device=self.embed.weight.device).manual_seed(seed)

        def tn(shape):
            t = torch.empty(shape, device=self.embed.weight.device)
            return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)

        D = self.c["hidden"]
        z = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z / D)                       # EmbeddingStandardParam: 1 / Embed
        self.lm_head.weight.copy_(z / math.sqrt(D))          # same key as the embedding in Levanter
        for blk in self.layers:
            for lin in (blk.q_proj, blk.k_proj, blk.v_proj, blk.o_proj, blk.gate_proj, blk.up_proj, blk.down_proj):
                lin.weight.copy_(tn(lin.weight.shape) / math.sqrt(lin.weight.shape[1]))
        for n, p in self.named_parameters():
            if p.ndim == 1:
                p.fill_(0.0 if n.endswith((".late_gate", ".ktaps", ".vtaps")) else 1.0)

    def hidden(self, ids, cos, sin, cu_seqlens, max_seqlen):
        """ids [N] (windows flattened) -> final-normed hidden states [N, D] in bf16."""
        x = self.embed(ids).to(torch.bfloat16)
        for blk in self.layers:
            x = blk(x, cos, sin, cu_seqlens, max_seqlen)
        return rms_norm(x, self.norm, self.c["eps"])


def doc_boundaries(ids_2d):
    """ids [B, T] (CPU or GPU) -> cu_seqlens int32 over the flattened B*T tokens: a document starts at every window
    start and after every EOS (Levanter: segment id = cumsum(token[t-1] == EOS))."""
    B, T = ids_2d.shape
    starts = torch.zeros(B, T, dtype=torch.bool, device=ids_2d.device)
    starts[:, 0] = True
    starts[:, 1:] = ids_2d[:, :-1] == EOS_ID
    pos = torch.nonzero(starts.flatten()).flatten().to(torch.int32)
    cu = torch.cat([pos, torch.tensor([B * T], dtype=torch.int32, device=ids_2d.device)])
    max_len = int((cu[1:] - cu[:-1]).max())
    return cu, max_len


class _M:
    """Spec 8.2 model object."""

    def __init__(self, model, tok, device, context):
        self.model, self.tok, self.device = model, tok, device
        self.bos_id = None   # training windows start anywhere in a session, without an added BOS
        self.context = context
        self._rope = rope_tables(context, model.c["head_dim"], model.c["rope_theta"], device)

    def tokenize(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def detokenize(self, ids):
        return self.tok.decode(list(ids), skip_special_tokens=False)

    @torch.no_grad()
    def logits(self, ids):
        ids = ids.to(self.device)
        B, T = ids.shape
        assert T <= self.context
        cu, mx = doc_boundaries(ids)
        cos, sin = self._rope[0][:T].repeat(B, 1), self._rope[1][:T].repeat(B, 1)
        h = self.model.hidden(ids.flatten(), cos, sin, cu, mx)
        W = self.model.lm_head.weight.to(torch.bfloat16)
        out = torch.empty(B * T, W.shape[0], dtype=torch.float32, device=self.device)
        for i in range(0, B * T, 4096):
            out[i:i + 4096] = (h[i:i + 4096] @ W.t()).float()
        return out.view(B, T, -1)


def load(out_dir, device):
    from tokenizers import Tokenizer
    cfg = json.load(open(os.path.join(out_dir, "config.json")))
    model = Qwen3(cfg["model"]).to(device)
    sd = torch.load(os.path.join(out_dir, "model.pt"), map_location=device)
    model.load_state_dict(sd)
    model.eval()
    tok = Tokenizer.from_file(os.path.join(out_dir, "tokenizer.json"))
    return _M(model, tok, torch.device(device), cfg["model"]["seq_len"])
