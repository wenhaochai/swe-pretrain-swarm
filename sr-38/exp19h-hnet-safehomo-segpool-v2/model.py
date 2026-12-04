"""Non-Lazy End-of-Chunk + Causal Segment-Pool (`eoc_segpool`) H-Net wrapped around frozen data_ref v2 Inkling 2 Mini.

Implements Cartesia Research's dynamic chunking architecture (Hwang et al. 2025, arXiv:2507.07955)
around the 100% byte-identical `/opt/start/data_ref` v2 `12L x 1024D` single-pass Inkling 2 Mini trunk:
  - `TiktokenMicroTokenizer` (`SAFE_HOMO128_BPE_PAT`, `V=24576 = 12*2048`, `0.0%` `<tool_args>` straddling)
    or exact UTF-8 `ByteTokenizer` (`V=264 = 33*8`)
  - Compile-away 4-channel `DualSurface` (`lexical.py`: `InSurface` + `SurfHead`, `0.000s` eval cost)
  - Full-rank outer causal encoder & decoder (`d_outer=1024, outer_inter=2048, n_enc=2, n_dec=2`)
  - Causal Non-Lazy EOC + Segment-Mean-Pool router (`eoc_segpool`, `R=2.0`)
  - Eval-time `M`-invariant `M_pad = ceil(N/64)*64` chunk padding (`cu_eval = [chunk_starts..., M_pad]`)
    guaranteeing bitwise `0.0` CUDA BF16 `causal_check` on Hopper H100
  - Training-time fixed-floor dummy-doc bucket padding eliminating DDP rank stragglers & mid-run recompiles
"""
import atexit
import base64
import json
import math
import os
import re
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
import lexical as LEX
from hnet_scan import causal_linear_scan

BOS_ID = 256
EOS_ID = 257
PAD_ID = 258
BYTE_VOCAB = 264  # 33 * 8 -> zero shard padding in 8-GPU ZeRO-1 lm_head

_RE_GUTTER_BYTES = re.compile(rb"^[\r\n]+ *[0-9]{1,6}\t$")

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
    "tokenizer_type": "micro",     # "micro" (Tiktoken BPE V=24576) or "byte" (V=264)
    "vocab": 24576,
    "bos_id": 24573,
    "eos_id": 24574,
    "pad_id": 24575,
    "seq_len": 32768,
    "d_outer": 1024,
    "outer_inter": 2048,
    "n_enc": 2,
    "n_dec": 2,
    "ema_groups": 4,
    "hnet_mode": "eoc_segpool",    # "eoc", "eoc_segpool", or "lhnet_cos"
    "target_ratio": 2.0,
    "ratio_loss_weight": 0.10,
    "trunk_bucket": 4096,
    "checkpoint_outer": True,
    "emb_drop": 0.0,
    "eps": 1e-6,
    "trunk": dict(DATA_REF_V2_TRUNK_CONFIG),  # EXACT frozen data_ref v2 12L x 1024D Inkling 2 Mini trunk
}


# ==============================================================================
# Tokenizers (`ByteTokenizer` + `TiktokenMicroTokenizer` + Transducer Tables)
# ==============================================================================
class ByteTokenizer:
    def __init__(self, vocab: int = BYTE_VOCAB, bos_id: int = BOS_ID, eos_id: int = EOS_ID):
        self.vocab_size = int(vocab)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self.special_tokens = {"<|bos|>": self.bos_id, "<|eos|>": self.eos_id}
        self.pb = [bytes([b]) if b < 256 else b"" for b in range(self.vocab_size)]
        self.mergeable_ranks = {bytes([b]): b for b in range(min(256, self.vocab_size))}

    def encode(self, text: str):
        return list(text.encode("utf-8"))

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
            idx = np.arange(n, dtype=np.int64)
            return np.stack((idx, idx + 1), axis=1)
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
        self.mergeable_ranks = ranks
        self.pb = list(vocab_bytes) + [b""] * len(self.special_tokens)
        self.bos_id = int(self.special_tokens.get("<|bos|>", self.n_base))
        self.eos_id = int(self.special_tokens.get("<|eos|>", self.n_base + 1))
        self._enc = tiktoken.Encoding(
            name="hnet_micro_bpe",
            pat_str=self.pat_str,
            mergeable_ranks=ranks,
            special_tokens=self.special_tokens,
        )
        id_lens = [len(b) for b in vocab_bytes] + [0] * len(self.special_tokens)
        self.id_lens = np.asarray(id_lens, dtype=np.int64)

    @classmethod
    def from_file(cls, path: str):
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


def build_micro_transducer_tables(tok, vocab_size: int):
    """Constructs RFC-8259 JSON escape-conjugate (`phi_train`) and canonical surface (`canon_lut`) tables."""
    phi_train = np.full(vocab_size, -1, dtype=np.int64)
    bij_lut = np.full(vocab_size, -1, dtype=np.int64)
    canon_lut = np.arange(vocab_size, dtype=np.int64)
    stats = {"n_bij_pairs": 0, "n_sec_escape": 0, "n_gutter_trans": 0}
    mr = getattr(tok, "mergeable_ranks", None)
    if not mr:
        return phi_train, bij_lut, canon_lut, stats

    specials_set = set(getattr(tok, "special_tokens", {}).values())
    fwd_edges = {}
    escaped_targets = set()
    for b_seq, tid in mr.items():
        tid_i = int(tid)
        if tid_i < 0 or tid_i >= vocab_size or tid_i in specials_set or not b_seq:
            continue
        b_esc = IT.rfc8259_escape_bytes(b_seq)
        if b_esc != b_seq:
            dst = mr.get(b_esc, -1)
            if 0 <= dst < vocab_size and dst != tid_i and dst not in specials_set:
                fwd_edges[tid_i] = int(dst)
                escaped_targets.add(int(dst))

    n_bij = 0
    for src, dst in sorted(fwd_edges.items()):
        if src not in escaped_targets and bij_lut[src] < 0 and bij_lut[dst] < 0:
            bij_lut[src] = dst
            bij_lut[dst] = src
            phi_train[src] = dst
            phi_train[dst] = src
            canon_lut[dst] = src
            n_bij += 1

    n_sec = 0
    for src, dst in sorted(fwd_edges.items()):
        if src in escaped_targets:
            if phi_train[dst] < 0 and dst != src:
                phi_train[dst] = src
                n_sec += 1
            canon_lut[dst] = int(canon_lut[src])

    nl_id = mr.get(b"\n", -1)
    esc_nl_id = mr.get(b"\\n", -1)
    n_gut = 0
    for b_seq, tid in mr.items():
        tid_i = int(tid)
        if tid_i < 0 or tid_i >= vocab_size or tid_i in specials_set or not b_seq:
            continue
        if _RE_GUTTER_BYTES.match(b_seq) is not None:
            if 0 <= nl_id < vocab_size and nl_id not in specials_set:
                canon_lut[tid_i] = int(nl_id)
            if phi_train[tid_i] < 0 and 0 <= esc_nl_id < vocab_size and esc_nl_id not in specials_set and tid_i != esc_nl_id:
                phi_train[tid_i] = int(esc_nl_id)
                n_gut += 1

    stats["n_bij_pairs"] = n_bij
    stats["n_sec_escape"] = n_sec
    stats["n_gutter_trans"] = n_gut
    return phi_train, bij_lut, canon_lut, stats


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
        # Shape [4, 1, d] (ndim == 3, matching trunk's k_sconv) so byte-identical optim_zero1.py routes dw_w to Adam
        self.dw_w = nn.Parameter(torch.zeros(4, 1, d))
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
        self.dw_w.zero_()
        self.dw_w[0].fill_(1.0)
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

        c, a_scan, b_scan = dw_fn(u, self.dw_w, self.ema_decay, not_doc_start, same1, same2, same3)
        y_ema = causal_linear_scan(a_scan.contiguous(), b_scan.contiguous())
        mixed = mix_fn(y_ema, c, v, self.ema_alpha, dt)
        x = x + F.linear(mixed, self.out_proj.weight.to(dt))

        h2 = _rms_norm(x, self.norm2, self.eps)
        g_pre = F.linear(h2, self.w_gate.weight.to(dt))
        up = F.linear(h2, self.w_up.weight.to(dt))
        x = x + F.linear(swiglu_fn(g_pre, up, dt), self.w_down.weight.to(dt))
        return x


class _MuonLayerView:
    """Zero-state view exposing all 2D hidden matrices via `model.layers` for byte-identical `optim_zero1.py`."""

    def __init__(self, owner: "HNetInkling2Mini"):
        self._owner = owner

    def named_parameters(self):
        m = self._owner
        idx = 0
        for blk in m.enc_layers:
            for _, p in blk.named_parameters():
                if p.ndim == 2:
                    yield f"m_{idx}", p
                    idx += 1
        if m.router_q is not None:
            yield f"m_{idx}", m.router_q.weight
            idx += 1
            yield f"m_{idx}", m.router_k.weight
            idx += 1
        elif m.router_w1 is not None:
            yield f"m_{idx}", m.router_w1.weight
            idx += 1
        yield f"m_{idx}", m.proj_up.weight
        idx += 1
        if m.proj_pool is not None:
            yield f"m_{idx}", m.proj_pool.weight
            idx += 1
        yield f"m_{idx}", m.proj_down.weight
        idx += 1
        for blk in m.trunk.layers:
            for _, p in blk.named_parameters():
                if p.ndim == 2:
                    yield f"m_{idx}", p
                    idx += 1
        for blk in m.dec_layers:
            for _, p in blk.named_parameters():
                if p.ndim == 2:
                    yield f"m_{idx}", p
                    idx += 1


# ==============================================================================
# H-Net Dynamic Chunking Wrapper around Frozen data_ref v2 Inkling2Mini Trunk
# ==============================================================================
class HNetInkling2Mini(nn.Module):
    """Non-Lazy EOC + Segment-Pool H-Net outer network + frozen 12L x 1024D Inkling 2 Mini trunk."""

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
        self.hnet_mode = str(self.c.get("hnet_mode", "eoc_segpool"))
        self.target_ratio = float(self.c.get("target_ratio", 2.0))
        self.eps = eps

        self.embed = nn.Embedding(V, Db)
        self.embed_norm = nn.Parameter(torch.ones(Db))
        self.enc_layers = nn.ModuleList([
            OuterCausalBlock(Db, inter, self.c.get("ema_groups", 4), eps)
            for _ in range(int(self.c["n_enc"]))
        ])

        if self.hnet_mode == "lhnet_cos":
            self.router_q = nn.Linear(Db, Db, bias=False)
            self.router_k = nn.Linear(Db, Db, bias=False)
            self.router_w1 = None
            self.router_w2 = None
            self.router_b2 = None
        else:
            r_hid = max(64, Db // 2)
            self.router_w1 = nn.Linear(2 * Db, r_hid, bias=False)
            # 1D vector (ndim == 1) so byte-identical optim_zero1.py routes router_w2 + router_b2 to Adam
            self.router_w2 = nn.Parameter(torch.zeros(r_hid))
            self.router_b2 = nn.Parameter(torch.zeros(1))
            self.router_q = None
            self.router_k = None

        self.proj_up = nn.Linear(Db, Dt, bias=False)
        if self.hnet_mode == "eoc_segpool":
            self.proj_pool = nn.Linear(Db, Dt, bias=False)
        else:
            self.proj_pool = None
        self.proj_down = nn.Linear(Dt, Db, bias=False)
        self.bnd_embed = nn.Parameter(torch.zeros(Db))
        self.res_scale = nn.Parameter(torch.ones(Db))

        self.trunk = IT.Inkling2Mini(trunk_cfg)
        del self.trunk.embed
        del self.trunk.lm_head

        self.dec_layers = nn.ModuleList([
            OuterCausalBlock(Db, inter, self.c.get("ema_groups", 4), eps)
            for _ in range(int(self.c["n_dec"]))
        ])
        self.norm = nn.Parameter(torch.ones(Db))
        self.lm_head = nn.Linear(Db, V, bias=False)

        self.register_buffer("surface_rows", None, persistent=False)
        self.register_buffer("head_surface_rows", None, persistent=False)
        self.emb_drop_p = float(self.c.get("emb_drop", 0.0))
        self._ws_dirty = True

    @property
    def layers(self):
        return [_MuonLayerView(self)]

    def set_dropout(self, emb_p: float = 0.0):
        self.emb_drop_p = max(0.0, float(emb_p))

    def set_reg_rates(self, emb_drop: float = 0.0, **kw):
        self.emb_drop_p = max(0.0, float(emb_drop))

    def mark_weights_dirty(self):
        self._ws_dirty = True
        self.trunk.mark_weights_dirty()

    @torch.no_grad()
    def init_weights(self, seed: int):
        dev = self.embed.weight.device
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

        if self.proj_pool is not None:
            # Variance-preserving split (0.85^2 + 0.527^2 == 1.0) under Hyperball norm lock
            self.proj_up.weight.copy_(_tn(self.proj_up.weight.shape) * (0.85 / math.sqrt(Db)))
            self.proj_pool.weight.copy_(_tn(self.proj_pool.weight.shape) * (0.527 / math.sqrt(Db)))
        else:
            self.proj_up.weight.copy_(_tn(self.proj_up.weight.shape) / math.sqrt(Db))
        self.proj_down.weight.copy_(_tn(self.proj_down.weight.shape) / math.sqrt(Dt))
        self.bnd_embed.zero_()
        self.res_scale.fill_(1.0)

        if self.router_q is not None:
            self.router_q.weight.copy_(_tn(self.router_q.weight.shape) / math.sqrt(Db))
            self.router_k.weight.copy_(_tn(self.router_k.weight.shape) / math.sqrt(Db))
        else:
            self.router_w1.weight.copy_(_tn(self.router_w1.weight.shape) / math.sqrt(2 * Db))
            w2 = _tn(self.router_w2.shape) * (0.5 / math.sqrt(self.router_w2.numel()))
            w2.sub_(w2.mean())
            self.router_w2.copy_(w2)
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

    def _run_frozen_trunk(
        self, z_in: torch.Tensor, cu_chunks: torch.Tensor, n_outer: int = 0, num_passes=None
    ) -> torch.Tensor:
        """Run the EXACT frozen data_ref v2 Inkling2Mini trunk on chunk embeddings [M, Dt]."""
        trunk = self.trunk
        M_orig = z_in.shape[0]
        act_dt = torch.bfloat16 if z_in.is_cuda else torch.float32
        eps = trunk.c["eps"]

        # Fixed-floor dummy-doc bucket during CUDA training -> 1 static Inductor shape across all 8 ranks
        bucket = int(self.c.get("trunk_bucket", 4096)) if (z_in.is_cuda and self.training) else 1
        if bucket > 1:
            m_round = ((M_orig + bucket - 1) // bucket) * bucket
            if n_outer > 0:
                m_floor_raw = int(math.ceil(float(n_outer) * 1.125 / max(1.0, self.target_ratio)))
                m_floor = min(n_outer, ((m_floor_raw + bucket - 1) // bucket) * bucket)
                m_target = max(m_floor, m_round)
            else:
                m_target = m_round
            pad_m = max(0, m_target - M_orig)
        else:
            pad_m = 0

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
        not_doc_start = (1.0 - doc_start).unsqueeze(-1)

        if self.surface_rows is not None and self.surface_rows.numel() > 0:
            x = LEX.embed(ids, self.embed.weight, self.surface_rows)
        else:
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
            logits_r = F.linear(r_h.to(act_dt), self.router_w2.unsqueeze(0).to(act_dt)).float().squeeze(-1) + self.router_b2.float()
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

        # 2. Extract dynamic chunks & causal intra-chunk segment mean pooling
        idx = torch.nonzero(b_bool, as_tuple=False).squeeze(-1)
        M = int(idx.numel())
        chunk_ds = ds_bool.index_select(0, idx)
        chunk_starts = torch.nonzero(chunk_ds, as_tuple=False).squeeze(-1).to(torch.int32)

        h_sel = h_enc.index_select(0, idx)
        seg_mean = None
        if self.proj_pool is not None:
            prev_b = F.pad(b_f[:-1], (1, 0), value=1.0) if N > 1 else torch.ones_like(b_f)
            a_seg = ((1.0 - prev_b) * (1.0 - doc_start)).unsqueeze(-1).contiguous()
            seg_sum = causal_linear_scan(a_seg, h_enc.float())
            seg_cnt = causal_linear_scan(a_seg, torch.ones((N, 1), dtype=torch.float32, device=dev)).clamp(min=1.0)
            seg_mean = (seg_sum / seg_cnt).index_select(0, idx).to(act_dt)

        P_m = p.index_select(0, idx).unsqueeze(-1)
        not_chunk_ds = (1.0 - chunk_ds.float()).unsqueeze(-1)

        # At eval (`not self.training`), pad chunk sequence to M_pad = ceil(max(M,N)/64)*64 and extend
        # the final document in `cu_chunks` to `M_pad` so EVERY cuBLASLt / FA3 / Triton launch shape and
        # `cu_f`/`mx` metadata is 100% invariant to `M` -> bitwise `0.0` CUDA BF16 causal_check!
        if not self.training:
            M_pad = ((max(M, N) + 63) // 64) * 64
            pad_eval = M_pad - M
            if pad_eval > 0:
                h_sel = F.pad(h_sel, (0, 0, 0, pad_eval), value=0.0)
                if seg_mean is not None:
                    seg_mean = F.pad(seg_mean, (0, 0, 0, pad_eval), value=0.0)
                P_m = F.pad(P_m, (0, 0, 0, pad_eval), value=0.0)
                not_chunk_ds = F.pad(not_chunk_ds, (0, 0, 0, pad_eval), value=0.0)
            cu_chunks = torch.cat([chunk_starts, torch.tensor([M_pad], dtype=torch.int32, device=dev)])
        else:
            cu_chunks = torch.cat([chunk_starts, torch.tensor([M], dtype=torch.int32, device=dev)])

        z_in = F.linear(h_sel, self.proj_up.weight.to(act_dt))
        if seg_mean is not None:
            z_in = z_in + F.linear(seg_mean, self.proj_pool.weight.to(act_dt))

        # 3. Run the EXACT frozen 12L x 1024D Inkling 2 Mini trunk
        z_out = self._run_frozen_trunk(z_in, cu_chunks, n_outer=N)

        # 4. Chunk-space causal EMA smoothing
        a_chunk = ((1.0 - P_m) * not_chunk_ds).contiguous()
        b_chunk = (P_m * z_out.float()).contiguous()
        bar_z = causal_linear_scan(a_chunk, b_chunk).to(act_dt)

        # 5. Immediate causal upsampling with STE confidence gate + boundary refresh
        z_dec = F.linear(bar_z, self.proj_down.weight.to(act_dt))
        chunk_id = torch.cumsum(b_bool.long(), dim=0) - 1
        z_up = z_dec.index_select(0, chunk_id)

        g_conf = torch.where(b_bool, p, 1.0 - p).unsqueeze(-1)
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
        hsr = self.model.head_surface_rows
        try:
            ver = int(w._version)
        except RuntimeError:
            ver = -1
        hsr_ver = -1 if (hsr is None or hsr.numel() == 0) else 1
        key = (id(w), int(w.data_ptr()), ver, hsr_ver, dtype, w.device)
        if self._head_cache is not None and self._head_cache[0] == key:
            return self._head_cache[1]
        W = LEX.compose_vocab(w, hsr) if (hsr is not None and hsr.numel() > 0) else w
        wc = W.to(dtype).contiguous()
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


def load(out_dir: str, device=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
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
        context=int(m_cfg.get("seq_len", 32768)),
        temp=float(cfg.get("eval_temp", 1.0)),
    )
