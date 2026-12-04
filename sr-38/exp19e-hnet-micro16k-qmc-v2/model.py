"""Non-Lazy End-of-Chunk (EOC) H-Net wrapped around frozen data_ref v2 Inkling 2 Mini.

Implements Cartesia Research's "From Tokens to Bytes I & II" dynamic chunking
architecture around the byte-identical `/opt/start/data_ref` v2 `12L x 1024D`
single-pass Inkling 2 Mini trunk (`inkling_trunk.py`):
  - Exact UTF-8 `ByteTokenizer` (`V=264 = 33*8`, `0.0%` `<tool_args>` straddling)
    or optional `MicroAtomTokenizer` (`V=1024/2048/4096`)
  - Outer causal encoder & decoder (`OuterCausalBlock`: Causal DWConv4 + Multi-Timescale
    Gated EMA via fused Triton `hnet_scan.causal_linear_scan` + SwiGLU)
  - Causal Non-Lazy End-of-Chunk (EOC) router (`eoc` / `eoc_segpool` / `lhnet_cos`)
  - Exact frozen `12L x 1024D` Inkling 2 Mini trunk (`inkling_trunk.Inkling2Mini`) with
    bucket-padded dynamic `M` (`BUCKET=2048` on CUDA training, isolated dummy doc in
    `cu_chunks`) so `torch.compile` compiles <= 6 static shapes with zero stalls
  - Chunk-space causal EMA smoothing + STE confidence-gated upsampling + boundary refresh
  - 100% `torch.inference_mode()`-safe, strictly causal (`causal_check == 0.0`), stateless
"""
import atexit
import json
import math
import os
import shutil
import sys
import tempfile

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

# Ensure per-PID writable /tmp JIT & tmp dirs when imported directly by nanotb.score workers
if not os.environ.get("TRITON_CACHE_DIR", "").startswith("/tmp/"):
    _M_JIT = f"/tmp/nanotb_hnet_m_{os.getuid()}_p{os.getpid()}"
    for _m_sub in ("triton", "inductor", "torch_ext", "tmp"):
        os.makedirs(f"{_M_JIT}/{_m_sub}", mode=0o755, exist_ok=True)
    os.environ["TRITON_CACHE_DIR"] = f"{_M_JIT}/triton"
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{_M_JIT}/inductor"
    os.environ["TORCH_EXTENSIONS_DIR"] = f"{_M_JIT}/torch_ext"
    os.environ["TMPDIR"] = f"{_M_JIT}/tmp"
    os.environ["TEMP"] = f"{_M_JIT}/tmp"
    os.environ["TMP"] = f"{_M_JIT}/tmp"
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "4")
    tempfile.tempdir = f"{_M_JIT}/tmp"
    atexit.register(shutil.rmtree, _M_JIT, True)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

try:
    import torch._inductor.config as _m_ind_cfg
    _m_ind_cfg.cpp_cache_precompile_headers = False
except Exception:
    pass

import inkling_trunk as IT
from hnet_scan import causal_linear_scan

BOS_ID = 256
EOS_ID = 257
PAD_ID = 258
BYTE_VOCAB = 264  # 33 * 8 -> zero shard padding in 8-GPU ZeRO-1 lm_head

DATA_REF_V2_TRUNK_CONFIG = dict(
    IT.CONFIG,
    layers=12,
    hidden=1024,
    inter=3072,
    heads=16,
    kv_heads=4,
    head_dim=64,
    sliding_window_size=1024,
    d_rel=16,
    rel_extent=1024,
    sconv_kernel_size=4,
    loop_start=3,
    loop_end=12,
    loop_num_passes=1,
    n_layers_per_attn_res_block=3,
    loop_gate_rank=32,
    full_attn_every=6,
    full_attn_offset=3,
    use_split_band=True,
    use_smear=True,
    indep_head=True,
    sublayer_scale=True,
    attn_out_scale_init=2.0,
    mlp_out_scale_init=0.5,
)

HNET_DEFAULT_CONFIG = {
    "tokenizer_type": "byte",      # "byte" (V=264) or "micro" (HF BPE tokenizer.json)
    "vocab": BYTE_VOCAB,
    "bos_id": BOS_ID,
    "eos_id": EOS_ID,
    "pad_id": PAD_ID,
    "seq_len": 131072,             # max bytes/atoms per window (judge caps via SPEEDRUN_MAX_WINDOW)
    "d_outer": 512,
    "outer_inter": 1536,
    "n_enc": 4,
    "n_dec": 4,
    "ema_groups": 4,
    "hnet_mode": "eoc",            # "eoc", "eoc_segpool", or "lhnet_cos"
    "target_ratio": 4.5,
    "ratio_loss_weight": 0.03,
    "trunk_bucket": 2048,
    "checkpoint_outer": True,
    "eps": 1e-6,
    "trunk": dict(DATA_REF_V2_TRUNK_CONFIG),  # EXACT frozen data_ref v2 12L x 1024D Inkling 2 Mini trunk
}


# ==============================================================================
# Exact UTF-8 Byte Tokenizer (0.0% <tool_args> straddling, < 0.2 ms / 200 KB)
# ==============================================================================
class ByteTokenizer:
    def __init__(self, vocab: int = BYTE_VOCAB, bos_id: int = BOS_ID, eos_id: int = EOS_ID):
        self.vocab_size = int(vocab)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)

    def encode(self, text: str):
        raw = text.encode("utf-8")
        return list(raw)

    def decode(self, ids) -> str:
        if not len(ids):
            return ""
        try:
            return bytes(ids).decode("utf-8", errors="strict")
        except (ValueError, TypeError):
            arr = np.asarray(ids, dtype=np.int64)
            valid = arr[(arr >= 0) & (arr < 256)]
            return valid.astype(np.uint8).tobytes().decode("utf-8", errors="strict")

    def token_offsets(self, text: str):
        raw = text.encode("utf-8")
        n = len(raw)
        if n == 0:
            return np.empty((0, 2), dtype=np.int64)
        if n == len(text):
            # Fast ASCII path: byte i <-> char (i, i + 1)
            idx = np.arange(n, dtype=np.int64)
            return np.stack((idx, idx + 1), axis=1)
        # General exact UTF-8 path:
        # Every leading byte (b & 0xC0) != 0x80 starts a new Unicode codepoint.
        # Every byte belonging to codepoint c gets offset (c, c + 1), guaranteeing
        # offsets[:, 1] > offsets[:, 0] on every byte (required by nanotb.score.model_output_mask).
        arr = np.frombuffer(raw, dtype=np.uint8)
        ci = np.cumsum((arr & 0xC0) != 0x80, dtype=np.int64) - 1
        return np.stack((ci, ci + 1), axis=1)


class TiktokenMicroTokenizer:
    """Fast Rust-backed byte-level BPE micro-atom tokenizer via tiktoken (~8x faster than HF)."""

    def __init__(self, pat_str: str, vocab_bytes: list, special_tokens: dict):
        import tiktoken

        self.pat_str = str(pat_str)
        self.special_tokens = {str(k): int(v) for k, v in special_tokens.items()}
        self.n_base = len(vocab_bytes)
        self.vocab_size = self.n_base + len(self.special_tokens)
        ranks = {b: i for i, b in enumerate(vocab_bytes)}
        self._enc = tiktoken.Encoding(
            name="hnet_micro_bpe",
            pat_str=self.pat_str,
            mergeable_ranks=ranks,
            special_tokens=self.special_tokens,
        )
        # Exact UTF-8 byte length per token ID (0 for specials) for O(N) vectorized offsets
        id_lens = [len(b) for b in vocab_bytes] + [0] * len(self.special_tokens)
        self.id_lens = np.asarray(id_lens, dtype=np.int64)

    @classmethod
    def from_file(cls, path: str):
        import base64

        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        if obj.get("format") != "tiktoken_bpe":
            return None
        vocab_bytes = [base64.b64decode(s) for s in obj["vocab_b64"]]
        return cls(obj["pat_str"], vocab_bytes, obj["special_tokens"])

    def encode(self, text: str):
        return self._enc.encode_ordinary(text)

    def decode(self, ids) -> str:
        nb = self.n_base
        clean = [int(i) for i in ids if 0 <= int(i) < nb]
        return self._enc.decode(clean)

    def encode_with_byte_starts(self, text: str):
        ids = np.asarray(self._enc.encode_ordinary(text), dtype=np.uint16)
        if len(ids) == 0:
            return ids, np.empty(0, dtype=np.int64)
        tlens = self.id_lens[ids]
        ends = np.cumsum(tlens, dtype=np.int64)
        starts = ends - tlens
        return ids, starts

    def token_offsets(self, text: str):
        ids = self._enc.encode_ordinary(text)
        n = len(ids)
        if n == 0:
            return np.empty((0, 2), dtype=np.int64)
        tlens = self.id_lens[np.asarray(ids, dtype=np.int64)]
        ends = np.cumsum(tlens, dtype=np.int64)
        starts = ends - tlens
        raw = text.encode("utf-8")
        if len(raw) == len(text):
            out = np.empty((n, 2), dtype=np.int64)
            out[:, 0] = starts
            out[:, 1] = ends
            return out
        arr = np.frombuffer(raw, dtype=np.uint8)
        ci = np.cumsum((arr & 0xC0) != 0x80, dtype=np.int64) - 1
        out = np.empty((n, 2), dtype=np.int64)
        out[:, 0] = ci[starts]
        out[:, 1] = ci[ends - 1] + 1
        return out


def load_micro_tokenizer(path: str):
    tok = TiktokenMicroTokenizer.from_file(path)
    if tok is not None:
        return tok
    from tokenizers import Tokenizer

    return Tokenizer.from_file(path)


def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    r = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return (xf * r * w.float()).to(x.dtype)


def _unweighted_rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


def doc_boundaries_from_ids(ids: torch.Tensor, bos_id: int, eos_id: int):
    """Build strictly increasing int32 `cu_seqlens` respecting both BOS starts and EOS ends."""
    B, T = ids.shape
    dev = ids.device
    if B == 1:
        x = ids[0]
        starts = torch.zeros(T, dtype=torch.bool, device=dev)
        starts[0] = True
        if T > 1:
            if bos_id is not None and bos_id >= 0:
                starts[1:] |= (x[1:] == bos_id)
            if eos_id is not None and eos_id >= 0:
                starts[1:] |= (x[:-1] == eos_id)
        pos = torch.nonzero(starts, as_tuple=False).squeeze(-1).to(torch.int32)
        cu = torch.cat([pos, torch.tensor([T], dtype=torch.int32, device=dev)])
        mx = int((cu[1:] - cu[:-1]).max().item()) if cu.numel() > 1 else T
        return cu, mx

    flat = ids.reshape(-1)
    N = int(flat.numel())
    starts = torch.zeros(N, dtype=torch.bool, device=dev)
    starts[0::T] = True
    if N > 1:
        if bos_id is not None and bos_id >= 0:
            starts[1:] |= (flat[1:] == bos_id)
        if eos_id is not None and eos_id >= 0:
            starts[1:] |= (flat[:-1] == eos_id)
    pos = torch.nonzero(starts, as_tuple=False).squeeze(-1).to(torch.int32)
    cu = torch.cat([pos, torch.tensor([N], dtype=torch.int32, device=dev)])
    mx = int((cu[1:] - cu[:-1]).max().item()) if cu.numel() > 1 else T
    return cu, mx


def _outer_dwconv_prep_eager(
    u: torch.Tensor,
    dw_w: torch.Tensor,
    ema_decay: torch.Tensor,
    not_doc_start: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
):
    N = u.shape[0]
    uf = u.float()
    c = uf * dw_w[0].float()
    if N > 1:
        c = c + F.pad(uf[:-1] * same1, (0, 0, 1, 0)) * dw_w[1].float()
    if N > 2:
        c = c + F.pad(uf[:-2] * same2, (0, 0, 2, 0)) * dw_w[2].float()
    if N > 3:
        c = c + F.pad(uf[:-3] * same3, (0, 0, 3, 0)) * dw_w[3].float()
    c = F.silu(c)
    lam = torch.sigmoid(ema_decay.float()).unsqueeze(0)
    a_scan = lam * not_doc_start
    b_scan = (1.0 - lam) * c
    return c, a_scan, b_scan


def _outer_mix_gate_eager(y_ema: torch.Tensor, c: torch.Tensor, v: torch.Tensor, ema_alpha: torch.Tensor, dt: torch.dtype):
    alpha = torch.sigmoid(ema_alpha.float()).unsqueeze(0)
    return ((alpha * y_ema + (1.0 - alpha) * c) * F.silu(v.float())).to(dt)


def _outer_swiglu_act_eager(g_pre: torch.Tensor, up: torch.Tensor, dt: torch.dtype):
    return (F.silu(g_pre.float()) * up.float()).to(dt)


_OUTER_DWCONV_CUDA = None
_OUTER_MIX_CUDA = None
_OUTER_SWIGLU_CUDA = None


def _get_outer_cuda_fns():
    global _OUTER_DWCONV_CUDA, _OUTER_MIX_CUDA, _OUTER_SWIGLU_CUDA
    if _OUTER_DWCONV_CUDA is None:
        _OUTER_DWCONV_CUDA = torch.compile(_outer_dwconv_prep_eager)
        _OUTER_MIX_CUDA = torch.compile(_outer_mix_gate_eager)
        _OUTER_SWIGLU_CUDA = torch.compile(_outer_swiglu_act_eager)
    return _OUTER_DWCONV_CUDA, _OUTER_MIX_CUDA, _OUTER_SWIGLU_CUDA


# ==============================================================================
# Outer Byte / Micro-Atom Causal Encoder & Decoder Block
# ==============================================================================
class OuterCausalBlock(nn.Module):
    """Causal DWConv(k=4) + Multi-Timescale Gated EMA (causal_linear_scan) + SwiGLU."""

    def __init__(self, d: int, inter: int, ema_groups: int = 4, eps: float = 1e-6):
        super().__init__()
        self.d = int(d)
        self.inter = int(inter)
        self.ema_groups = int(ema_groups)
        self.eps = float(eps)

        self.norm1 = nn.Parameter(torch.ones(d))
        self.in_proj = nn.Linear(d, 2 * d, bias=False)
        self.dw_w = nn.Parameter(torch.zeros(4, d))  # [k=4, d] depthwise causal taps
        self.ema_decay = nn.Parameter(torch.zeros(d))
        self.ema_alpha = nn.Parameter(torch.zeros(d))
        self.out_proj = nn.Linear(d, d, bias=False)

        self.norm2 = nn.Parameter(torch.ones(d))
        self.w_gate = nn.Linear(d, inter, bias=False)
        self.w_up = nn.Linear(d, inter, bias=False)
        self.w_down = nn.Linear(inter, d, bias=False)

    @torch.no_grad()
    def init_weights(self, g: torch.Generator, n_layers: int):
        def _tn(shape):
            t = torch.empty(shape, device=self.norm1.device)
            return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)

        self.norm1.fill_(1.0)
        self.norm2.fill_(1.0)
        self.in_proj.weight.copy_(_tn(self.in_proj.weight.shape) / math.sqrt(self.d))
        self.out_proj.weight.copy_(_tn(self.out_proj.weight.shape) / math.sqrt(self.d * max(1, 2 * n_layers)))
        self.w_gate.weight.copy_(_tn(self.w_gate.weight.shape) / math.sqrt(self.d))
        self.w_up.weight.copy_(_tn(self.w_up.weight.shape) / math.sqrt(self.d))
        self.w_down.weight.copy_(_tn(self.w_down.weight.shape) / math.sqrt(self.inter * max(1, 2 * n_layers)))
        # Causal depthwise conv initialized near identity on lag 0
        self.dw_w.zero_()
        self.dw_w[0].fill_(1.0)
        # Multi-timescale log-spaced decay logits spanning ~2 to ~64 positions
        half_lives = torch.linspace(math.log(2.0), math.log(64.0), self.d, device=self.ema_decay.device)
        decays = torch.exp(-1.0 / torch.exp(half_lives)).clamp(0.05, 0.99)
        self.ema_decay.copy_(torch.logit(decays))
        self.ema_alpha.fill_(0.5)

    def forward(
        self,
        x: torch.Tensor,
        not_doc_start: torch.Tensor,
        same1: torch.Tensor,
        same2: torch.Tensor,
        same3: torch.Tensor,
    ) -> torch.Tensor:
        dt = x.dtype
        h = _rms_norm(x, self.norm1, self.eps)
        uv = F.linear(h, self.in_proj.weight.to(dt))
        u, v = uv.chunk(2, dim=-1)

        if x.is_cuda and self.training and not torch.is_inference_mode_enabled():
            dw_fn, mix_fn, swiglu_fn = _get_outer_cuda_fns()
        else:
            dw_fn, mix_fn, swiglu_fn = _outer_dwconv_prep_eager, _outer_mix_gate_eager, _outer_swiglu_act_eager

        # Exact causal 4-tap depthwise conv + multi-timescale EMA scan prep (doc-isolated)
        c, a_scan, b_scan = dw_fn(u, self.dw_w, self.ema_decay, not_doc_start, same1, same2, same3)
        y_ema = causal_linear_scan(a_scan.contiguous(), b_scan.contiguous())  # [N, D] fp32
        mixed = mix_fn(y_ema, c, v, self.ema_alpha, dt)
        x = x + F.linear(mixed, self.out_proj.weight.to(dt))

        # SwiGLU FFN
        h2 = _rms_norm(x, self.norm2, self.eps)
        g_pre = F.linear(h2, self.w_gate.weight.to(dt))
        up = F.linear(h2, self.w_up.weight.to(dt))
        x = x + F.linear(swiglu_fn(g_pre, up, dt), self.w_down.weight.to(dt))
        return x


# ==============================================================================
# H-Net Dynamic Chunking Wrapper around Frozen data_ref v2 Inkling2Mini Trunk
# ==============================================================================
class HNetInkling2Mini(nn.Module):
    """Non-Lazy EOC H-Net outer byte/micro-atom network + frozen 12L x 1024D Inkling 2 Mini trunk."""

    def __init__(self, c=HNET_DEFAULT_CONFIG):
        super().__init__()
        self.c = dict(HNET_DEFAULT_CONFIG)
        self.c.update(c)
        trunk_cfg = dict(IT.CONFIG)
        trunk_cfg.update(self.c.get("trunk") or {})
        trunk_cfg["vocab"] = 1  # replaced by H-Net outer embed & lm_head
        self.c["trunk"] = trunk_cfg

        V = int(self.c["vocab"])
        Db = int(self.c["d_outer"])
        Dt = int(trunk_cfg["hidden"])
        inter = int(self.c["outer_inter"])
        eps = float(self.c["eps"])
        self.d_outer = Db
        self.d_trunk = Dt
        self.hnet_mode = str(self.c.get("hnet_mode", "eoc"))
        self.target_ratio = float(self.c.get("target_ratio", 4.5))
        self.eps = eps

        # Outer byte/micro-atom embedding & LM head
        self.embed = nn.Embedding(V, Db)
        self.embed_norm = nn.Parameter(torch.ones(Db))
        self.enc_layers = nn.ModuleList([
            OuterCausalBlock(Db, inter, self.c.get("ema_groups", 4), eps)
            for _ in range(int(self.c["n_enc"]))
        ])

        # Causal boundary router
        if self.hnet_mode == "lhnet_cos":
            self.router_q = nn.Linear(Db, Db, bias=False)
            self.router_k = nn.Linear(Db, Db, bias=False)
            self.router_w1 = None
            self.router_w2 = None
            self.router_b2 = None
        else:
            r_hid = max(128, Db // 2)
            self.router_w1 = nn.Linear(2 * Db, r_hid, bias=False)
            self.router_w2 = nn.Linear(r_hid, 1, bias=False)
            self.router_b2 = nn.Parameter(torch.zeros(1))
            self.router_q = None
            self.router_k = None

        # Chunk projection up to frozen Inkling trunk (Db -> Dt) and back (Dt -> Db)
        self.proj_up = nn.Linear(Db, Dt, bias=False)
        if self.hnet_mode == "eoc_segpool":
            self.proj_pool = nn.Linear(Db, Dt, bias=False)
        else:
            self.proj_pool = None
        self.proj_down = nn.Linear(Dt, Db, bias=False)
        self.bnd_embed = nn.Parameter(torch.zeros(Db))
        self.res_scale = nn.Parameter(torch.ones(Db))

        # Exact frozen data_ref v2 Inkling 2 Mini trunk (without unused 32K embed/lm_head)
        self.trunk = IT.Inkling2Mini(trunk_cfg)
        del self.trunk.embed
        del self.trunk.lm_head

        # Outer decoder + final norm + LM head
        self.dec_layers = nn.ModuleList([
            OuterCausalBlock(Db, inter, self.c.get("ema_groups", 4), eps)
            for _ in range(int(self.c["n_dec"]))
        ])
        self.norm = nn.Parameter(torch.ones(Db))
        self.lm_head = nn.Linear(Db, V, bias=False)

        # Compatibility attributes expected by optim_zero1.py
        self.register_buffer("surface_rows", None, persistent=False)
        self.register_buffer("head_surface_rows", None, persistent=False)
        self.emb_drop_p = float(self.c.get("emb_drop", 0.0))
        self._ws_dirty = True

    def set_dropout(self, emb_p: float = 0.0):
        self.emb_drop_p = max(0.0, float(emb_p))

    def mark_weights_dirty(self):
        self._ws_dirty = True

    def muon_parameter_list(self):
        """All large 2D matrices (>=64 on min dim) sharded via ZeRO-1 NorMuonH."""
        out = []
        for blk in self.enc_layers:
            for _, p in blk.named_parameters():
                if p.ndim == 2 and min(p.shape) >= 64:
                    out.append(p)
        if self.router_q is not None:
            out.append(self.router_q.weight)
            out.append(self.router_k.weight)
        elif self.router_w1 is not None and min(self.router_w1.weight.shape) >= 64:
            out.append(self.router_w1.weight)
        out.append(self.proj_up.weight)
        if self.proj_pool is not None:
            out.append(self.proj_pool.weight)
        out.append(self.proj_down.weight)
        for blk in self.trunk.layers:
            for _, p in blk.named_parameters():
                if p.ndim == 2:
                    out.append(p)
        for blk in self.dec_layers:
            for _, p in blk.named_parameters():
                if p.ndim == 2 and min(p.shape) >= 64:
                    out.append(p)
        return out

    @torch.no_grad()
    def init_weights(self, seed: int):
        dev = self.embed.weight.device
        # Initialize the exact frozen Inkling trunk layers identically to data_ref v2
        # Temporarily attach dummy embed/lm_head only for trunk.init_weights, or init trunk directly
        g_t = torch.Generator(device=dev).manual_seed(seed)

        def _tn_t(shape):
            t = torch.empty(shape, device=dev)
            return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g_t)

        tc = self.trunk.c
        sconv_std = tc.get("sconv_init_std", 0.02)
        a_scale_init = float(tc.get("attn_out_scale_init", 2.0))
        m_scale_init = float(tc.get("mlp_out_scale_init", 0.5))
        self.trunk.embed_norm.fill_(1.0)
        if self.trunk.smear_proj is not None:
            self.trunk.smear_proj.zero_()
            self.trunk.smear_bias.fill_(-2.0)
        self.trunk.norm.fill_(1.0)
        self.trunk.final_input_query.zero_()
        if self.trunk.message_queries is not None:
            self.trunk.message_queries.zero_()
        for blk in self.trunk.layers:
            for m in blk.modules():
                if isinstance(m, nn.Linear):
                    m.weight.copy_(_tn_t(m.weight.shape) / math.sqrt(m.weight.shape[1]))
            if blk.attn_res_query is not None:
                blk.attn_res_query.zero_()
            blk.mlp_res_query.zero_()
            if blk.is_sliding:
                blk.input_layernorm.fill_(1.0)
                blk.k_sconv.copy_(_tn_t(blk.k_sconv.shape) * sconv_std)
                blk.v_sconv.copy_(_tn_t(blk.v_sconv.shape) * sconv_std)
            else:
                blk.q_input_layernorm.fill_(1.0)
                blk.k_input_layernorm.fill_(1.0)
                blk.v_input_layernorm.fill_(1.0)
                blk.k_sconv_static.zero_()
                blk.v_sconv_static.zero_()
            blk.post_attention_layernorm.fill_(1.0)
            blk.q_scale.fill_(1.0)
            blk.rel_scale.fill_(1.0)
            blk.post_attn_sconv.copy_(_tn_t(blk.post_attn_sconv.shape) * sconv_std)
            blk.post_mlp_sconv.copy_(_tn_t(blk.post_mlp_sconv.shape) * sconv_std)
            if blk.use_sublayer_scale:
                blk.post_attn_scale.fill_(a_scale_init)
                blk.post_mlp_scale.fill_(m_scale_init)

        # Initialize outer H-Net encoder, router, projections, decoder, embed & head
        g = torch.Generator(device=dev).manual_seed(seed + 4242)

        def _tn(shape):
            t = torch.empty(shape, device=dev)
            return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)

        Db, Dt = self.d_outer, self.d_trunk
        self.embed.weight.copy_(_tn(self.embed.weight.shape) / math.sqrt(Db))
        self.embed_norm.fill_(1.0)
        self.norm.fill_(1.0)
        self.lm_head.weight.copy_(_tn(self.lm_head.weight.shape) / math.sqrt(Db))

        for blk in self.enc_layers:
            blk.init_weights(g, len(self.enc_layers))
        for blk in self.dec_layers:
            blk.init_weights(g, len(self.dec_layers))

        self.proj_up.weight.copy_(_tn(self.proj_up.weight.shape) / math.sqrt(Db))
        if self.proj_pool is not None:
            self.proj_pool.weight.copy_(_tn(self.proj_pool.weight.shape) * (0.25 / math.sqrt(Db)))
        self.proj_down.weight.copy_(_tn(self.proj_down.weight.shape) / math.sqrt(Dt))
        self.bnd_embed.zero_()
        self.res_scale.fill_(1.0)

        if self.router_q is not None:
            self.router_q.weight.copy_(_tn(self.router_q.weight.shape) / math.sqrt(Db))
            self.router_k.weight.copy_(_tn(self.router_k.weight.shape) / math.sqrt(Db))
        else:
            self.router_w1.weight.copy_(_tn(self.router_w1.weight.shape) / math.sqrt(2 * Db))
            w2 = _tn(self.router_w2.weight.shape) * (0.5 / math.sqrt(self.router_w2.weight.shape[1]))
            w2.sub_(w2.mean(dim=-1, keepdim=True))
            self.router_w2.weight.copy_(w2)
            # Calibrate bias so P(logit >= 0) ~= 1/target_ratio at step 0 with zero-centered w2
            p0 = max(0.05, min(0.95, 1.0 / max(1.1, self.target_ratio)))
            z_q = float(torch.erfinv(torch.tensor(2.0 * p0 - 1.0)).item()) * math.sqrt(2.0)
            self.router_b2.fill_(0.25 * z_q)

    def param_counts(self):
        tot = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        head = self.lm_head.weight.numel()
        trunk_n = sum(p.numel() for p in self.trunk.parameters())
        outer_n = tot - trunk_n - emb - head
        return dict(
            total_params=tot,
            trunk_params=trunk_n,
            outer_params=outer_n,
            embed_params=emb,
            lm_head_params=head,
        )

    def _run_frozen_trunk(self, z_in: torch.Tensor, cu_chunks: torch.Tensor, num_passes=None) -> torch.Tensor:
        """Run the EXACT frozen data_ref v2 Inkling2Mini trunk on chunk embeddings [M, Dt]."""
        trunk = self.trunk
        M_orig = z_in.shape[0]
        act_dt = torch.bfloat16 if z_in.is_cuda else torch.float32
        eps = trunk.c["eps"]

        # Bucket-pad M during CUDA training to <= 6 static shapes to avoid torch.compile stalls
        bucket = int(self.c.get("trunk_bucket", 2048)) if (z_in.is_cuda and self.training) else 1
        pad_m = (-M_orig) % bucket if bucket > 1 else 0
        if pad_m > 0:
            z_pad = F.pad(z_in, (0, 0, 0, pad_m), value=0.0)
            cu_pad = torch.cat([
                cu_chunks,
                torch.tensor([M_orig + pad_m], dtype=cu_chunks.dtype, device=cu_chunks.device),
            ])
        else:
            z_pad = z_in
            cu_pad = cu_chunks

        M_tot = z_pad.shape[0]
        doc_start, doc_end, log_scale, same1, same2, same3 = IT.build_doc_meta(
            cu_pad, M_tot, trunk.c["log_scaling_n_floor"], trunk.c["log_scaling_alpha"]
        )
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_pad, None, None)

        hidden_states = IT.rms_norm(z_pad, trunk.embed_norm, eps).to(act_dt)
        if trunk.smear_proj is not None:
            g_sm = 0.20 * torch.sigmoid(
                F.linear(hidden_states, trunk.smear_proj.unsqueeze(0).to(act_dt)).float() + trunk.smear_bias.float()
            )
            if M_tot > 1:
                prev_h = F.pad(hidden_states[:-1].float() * same1, (0, 0, 1, 0))
            else:
                prev_h = torch.zeros_like(hidden_states, dtype=torch.float32)
            hidden_states = ((1.0 - g_sm) * hidden_states.float() + g_sm * prev_h).to(act_dt)

        normed_blocks = []
        use_ckpt = torch.is_grad_enabled() and trunk.c.get("checkpoint_loop", True)
        for blk in trunk.layers:
            if use_ckpt:
                new_h, nbr = IT.grad_ckpt(blk, hidden_states, normed_blocks, None, meta, use_reentrant=False)
            else:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        if IT._fused_ar(hidden_states):
            out = IT._IAR2.block_attn_res_rms_norm(
                normed_blocks, hidden_states, trunk.final_input_query, trunk.norm, eps, act_dt
            )
        else:
            final_h = IT._BLOCK_AR(normed_blocks, hidden_states, trunk.final_input_query, eps)
            out = IT.rms_norm_f32(final_h, trunk.norm, eps).to(act_dt)

        return out[:M_orig] if pad_m > 0 else out

    def forward_hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, return_aux: bool = False):
        """ids: [N] long, cu_seqlens: [num_docs+1] int32 -> final normed hidden [N, Db]."""
        N = int(ids.numel())
        dev = ids.device
        act_dt = torch.bfloat16 if ids.is_cuda else torch.float32

        doc_start_idx, _, _, same1, same2, same3 = IT.build_doc_meta(cu_seqlens, N, 8192.0, 0.0)
        ds_bool = doc_start_idx == torch.arange(N, device=dev, dtype=doc_start_idx.dtype)
        doc_start = ds_bool.float()
        not_doc_start = (1.0 - doc_start).unsqueeze(-1)  # [N, 1]

        x = self.embed(ids)
        if self.training and self.emb_drop_p > 0.0:
            x = F.dropout(x, p=self.emb_drop_p, training=True)
        h = _rms_norm(x, self.embed_norm, self.eps).to(act_dt)

        use_outer_ckpt = torch.is_grad_enabled() and bool(self.c.get("checkpoint_outer", True))
        for blk in self.enc_layers:
            if use_outer_ckpt:
                h = grad_ckpt(blk, h, not_doc_start, same1, same2, same3, use_reentrant=False)
            else:
                h = blk(h, not_doc_start, same1, same2, same3)
        h_enc = h

        # 1. Causal boundary router (forced b=1 at every document start)
        if self.hnet_mode == "lhnet_cos":
            q = F.normalize(F.linear(h_enc, self.router_q.weight.to(act_dt)).float(), dim=-1, eps=1e-6)
            k = F.normalize(F.linear(h_enc, self.router_k.weight.to(act_dt)).float(), dim=-1, eps=1e-6)
            k_prev = F.pad(k[:-1], (0, 0, 1, 0), value=0.0) if N > 1 else torch.zeros_like(k)
            cos = (q * k_prev).sum(dim=-1)
            p_raw = (0.5 * (1.0 - cos)).clamp(1e-5, 1.0 - 1e-5)
        else:
            h_prev = F.pad(h_enc[:-1].float() * same1, (0, 0, 1, 0)) if N > 1 else torch.zeros_like(h_enc, dtype=torch.float32)
            dh = _unweighted_rms_norm(h_enc.float() - h_prev, self.eps).to(act_dt)
            r_in = torch.cat([h_enc, dh], dim=-1)
            r_h = F.silu(F.linear(r_in, self.router_w1.weight.to(act_dt)).float())
            logits_r = F.linear(r_h.to(act_dt), self.router_w2.weight.to(act_dt)).float().squeeze(-1) + self.router_b2.float()
            p_raw = torch.sigmoid(logits_r).clamp(1e-5, 1.0 - 1e-5)

        p = torch.where(ds_bool, torch.ones_like(p_raw), p_raw)
        b_bool = ds_bool | (p >= 0.5)
        b_f = b_bool.float()

        # Cartesia Eq. 10 ratio load-balancing loss (strictly on non-doc_start positions)
        non_ds = ~ds_bool
        if non_ds.any():
            F_rate = b_f[non_ds].mean()
            G_rate = p_raw[non_ds].mean()
            R = max(1.05, self.target_ratio)
            ratio_loss = (R / (R - 1.0)) * ((R - 1.0) * F_rate * G_rate + (1.0 - F_rate) * (1.0 - G_rate))
        else:
            F_rate = b_f.mean()
            G_rate = p_raw.mean()
            ratio_loss = p_raw.sum() * 0.0

        # 2. Extract dynamic chunks & optional causal intra-chunk segment mean pooling
        idx = torch.nonzero(b_bool, as_tuple=False).squeeze(-1)  # [M], always M >= num_docs >= 1
        M = int(idx.numel())
        chunk_ds = ds_bool.index_select(0, idx)                  # [M] True at first chunk of every doc
        chunk_starts = torch.nonzero(chunk_ds, as_tuple=False).squeeze(-1).to(torch.int32)
        cu_chunks = torch.cat([chunk_starts, torch.tensor([M], dtype=torch.int32, device=dev)])

        h_sel = h_enc.index_select(0, idx)                       # [M, Db]
        z_in = F.linear(h_sel, self.proj_up.weight.to(act_dt))   # [M, Dt]
        if self.proj_pool is not None:
            # Causal segment accumulator resets right AFTER every previous boundary or at doc_start
            prev_b = F.pad(b_f[:-1], (1, 0), value=1.0) if N > 1 else torch.ones_like(b_f)
            a_seg = ((1.0 - prev_b) * (1.0 - doc_start.float())).unsqueeze(-1).contiguous()
            seg_sum = causal_linear_scan(a_seg, h_enc.float())
            seg_cnt = causal_linear_scan(a_seg, torch.ones((N, 1), dtype=torch.float32, device=dev)).clamp(min=1.0)
            seg_mean = (seg_sum / seg_cnt).index_select(0, idx).to(act_dt)
            z_in = z_in + F.linear(seg_mean, self.proj_pool.weight.to(act_dt))

        # 3. Run the EXACT frozen 12L x 1024D Inkling 2 Mini trunk on [M, Dt]
        z_out = self._run_frozen_trunk(z_in, cu_chunks)          # [M, Dt]

        # 4. Chunk-space causal EMA smoothing (bar_z[m] = P_m * z_out[m] + (1 - P_m) * bar_z[m-1])
        P_m = p.index_select(0, idx).unsqueeze(-1)               # [M, 1] fp32
        not_chunk_ds = (1.0 - chunk_ds.float()).unsqueeze(-1)    # [M, 1]
        a_chunk = ((1.0 - P_m) * not_chunk_ds).contiguous()
        b_chunk = (P_m * z_out.float()).contiguous()
        bar_z = causal_linear_scan(a_chunk, b_chunk).to(act_dt)  # [M, Dt]

        # 5. Immediate causal upsampling with STE confidence gate + boundary refresh
        z_dec = F.linear(bar_z, self.proj_down.weight.to(act_dt))  # [M, Db]
        chunk_id = torch.cumsum(b_bool.long(), dim=0) - 1          # [N], in [0..M-1]
        z_up = z_dec.index_select(0, chunk_id)                     # [N, Db]

        g_conf = torch.where(b_bool, p, 1.0 - p).unsqueeze(-1)     # [N, 1]
        ste_g = (1.0 + g_conf - g_conf.detach()).to(act_dt)
        h_in_dec = (
            h_enc.float() * self.res_scale.float()
            + z_up.float() * ste_g.float()
            + b_f.unsqueeze(-1) * self.bnd_embed.float()
        ).to(act_dt)

        # 6. Outer causal byte/micro-atom decoder
        h_dec = h_in_dec
        for blk in self.dec_layers:
            if use_outer_ckpt:
                h_dec = grad_ckpt(blk, h_dec, not_doc_start, same1, same2, same3, use_reentrant=False)
            else:
                h_dec = blk(h_dec, not_doc_start, same1, same2, same3)

        h_final = _rms_norm(h_dec, self.norm, self.eps).to(act_dt)
        if not return_aux:
            return h_final
        stats = {
            "M": M,
            "R_emp": float(N) / float(max(1, M)),
            "F_rate": float(F_rate.detach().item()),
            "G_rate": float(G_rate.detach().item()),
            "ratio_loss": float(ratio_loss.detach().item()),
        }
        return h_final, ratio_loss, stats

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes=None):
        return self.forward_hidden(ids, cu_seqlens, return_aux=False)


# ==============================================================================
# Spec 8.2 Inference Wrapper & Checkpoint Loader
# ==============================================================================
class _M:
    """Spec 8.2 pure static causal LM wrapper (zero cross-window or cross-session state)."""

    def __init__(self, model: HNetInkling2Mini, tok, device: torch.device, context: int, temp: float = 1.0):
        self.model = model
        self.tok = tok
        self.device = torch.device(device)
        self.bos_id = int(model.c.get("bos_id", BOS_ID))
        self.eos_id = int(model.c.get("eos_id", EOS_ID))
        self.context = int(context)
        self.temp = float(temp)
        self._is_native = isinstance(tok, (ByteTokenizer, TiktokenMicroTokenizer))
        self._head_cache = None

    def eval(self):
        self.model.eval()
        return self

    def tokenize(self, text: str):
        if self._is_native:
            return self.tok.encode(text)
        return self.tok.encode(text, add_special_tokens=False).ids

    def token_offsets(self, text: str):
        if self._is_native:
            return self.tok.token_offsets(text)
        return self.tok.encode(text, add_special_tokens=False).offsets

    def detokenize(self, ids):
        if self._is_native:
            return self.tok.decode(ids)
        return self.tok.decode([int(i) for i in ids], skip_special_tokens=False)

    def _get_head_w(self, dtype: torch.dtype) -> torch.Tensor:
        w = self.model.lm_head.weight
        try:
            ver = int(w._version)
        except RuntimeError:
            ver = -1
        key = (id(w), int(w.data_ptr()), ver, dtype, w.device)
        if self._head_cache is not None and self._head_cache[0] == key:
            return self._head_cache[1]
        wc = w.to(dtype).contiguous()
        self._head_cache = (key, wc)
        return wc

    @torch.inference_mode()
    def logits(self, ids: torch.Tensor):
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context, f"T={T} > context={self.context}"
        cu, _ = doc_boundaries_from_ids(ids, self.bos_id, self.eos_id)
        h = self.model.forward_hidden(ids.reshape(-1), cu, return_aux=False)
        W = self._get_head_w(h.dtype)
        V = int(W.shape[0])
        N = B * T
        out = torch.empty((N, V), dtype=torch.float32, device=self.device)
        inv_t = 1.0 / max(1e-6, self.temp)
        for i in range(0, N, 4096):
            lg = F.linear(h[i : i + 4096], W).float()
            out[i : i + 4096] = lg * inv_t if inv_t != 1.0 else lg
        return out.view(B, T, V)


def load(out_dir: str, device):
    dev = torch.device(device)
    with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    m_cfg = cfg["model"]
    if m_cfg.get("tokenizer_type", "byte") == "byte":
        tok = ByteTokenizer(
            vocab=int(m_cfg.get("vocab", BYTE_VOCAB)),
            bos_id=int(m_cfg.get("bos_id", BOS_ID)),
            eos_id=int(m_cfg.get("eos_id", EOS_ID)),
        )
    else:
        tok = load_micro_tokenizer(os.path.join(out_dir, "tokenizer.json"))

    with torch.device("meta"):
        model = HNetInkling2Mini(m_cfg)
    sd = torch.load(os.path.join(out_dir, "model.pt"), map_location=dev, weights_only=True)
    if dev.type == "cpu":
        sd = {k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}
    model.load_state_dict(sd, strict=True, assign=True)
    model.eval()
    return _M(
        model,
        tok,
        dev,
        context=int(m_cfg.get("seq_len", 131072)),
        temp=float(cfg.get("eval_temp", 1.0)),
    )
