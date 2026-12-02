"""Pure-Static Unlooped `12L x 1024D` `Holo-Inkling-1x` (`sr-11/exp05`, `[A][15m]`, `<= 900 s`).

Pure-static (`0` hand-built copy modules, `0` TTA) `12L x 1024D` (`I=2304, H=16, KV=16, ve_heads=4, hd=64`,
`147.95M` active non-emb, `257.00M` total with `5` quarter-grouped Untied VE) unlooped trunk (`GROUP_A.md` §4):
  - `3:1` SWA-2048 : Full-32K schedule (`(layer_idx + 1) % 4 != 0` -> sliding 2048; layers 3, 7, 11 -> full 32K)
    running Hopper SM90 FlashAttention-3 (`H=16, KV=16` Full Multi-Value Attention)
  - `Partial DocRoPE-32` (`0..31`, Dual-Theta `10K` sliding / `500K` full + `SSMax` + `log_scale`) paired with
    zero-spill SM90 Triton Parallel-Scan `Holo-PPM*-32` (`32..63`, `inkling_holo.holo_scan`, multi-horizon complex
    unitary-rotated exponential suffix states `gamma in {0.35, 0.65, 0.82}`) + `Untied-VE AtomBridge` + `1-Hop KeyShift`
    + `LexSym` Q/K initialization across all `12` layers
  - Unnormed Convex `LexMix-V` (`2*(1 - sig)*v_raw + 2*sig*ve`) + Gated Diagonal Self-Value Bypass
    (`2 * sigmoid(o_gate_proj(q_in)) * (attn_out + diag_beta * v)`) preserving current-token lexical magnitude
    under `1-Hop KeyShift` (`-0.0602` BPB 2-seed repo-disjoint `/data/train` gain vs `exp04` `Inkling-1x`)
  - `5` Untied Quarter-Grouped Token Value Embeddings (`ve_embeds`, `ve_heads=4`, `cycle5`) across layers `0..11`
    with `PerHead-VE` `DualSurface` (`lexical.embed_per_head`), folded bit-exactly pre-save (`0.000 s` eval cost)
  - Fused 396-CTA Hopper SM90 Asymmetric Sigmoid Logit Softcap (`23 * sigmoid((logits + 5) / 7.5)`)
  - Zero-spill SM90 fused Triton `_BlockAttnRes` (`inkling_attnres.py`) and Softcapped SwiGLU (`I=2304`)
  - `CopyTikTok` custom `V=32,768` BPE + `SysBodyMacro` (`system_bodies`) + bilateral `DualSurface` (`lexical.py`).

Spec 8.2 interface: `load(out_dir, device)` -> `M` with `tokenize` / `detokenize` / `token_offsets` /
`bos_id` / `context` / `logits`.
"""
import base64
import inspect
import json
import math
import os
import re

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

import inkling_attnres
import inkling_holo
import inkling_sconv
import lexical

BOS_ID, EOS_ID = 128000, 128001

ISO_HOMO_COPY_BPE_PAT = (
    r'[\r\n]+ *\p{N}{1,6}\t|'
    r'(?:\\\\[nrt])+[\t ]*|(?:\\[nrt])+[\t ]*|'
    r' ?(?:\\\\["\'\\])+[^\s\\\p{L}\p{N}"]*| ?(?:\\["\'\\])+[^\s\\\p{L}\p{N}"]*|\\u[0-9a-fA-F]{4}|'
    r'(?:\'s|\'t|\'re|\'ve|\'m|\'ll|\'d)|'
    r'[^\r\n\t"\p{L}\p{N}\\]?\p{L}+|\p{N}{1,3}|'
    r' ?[^\s\\\p{L}\p{N}]+|\\+|[\r\n]+[\t ]*|\t+| +|\s+'
)
COPY_BPE_PAT = ISO_HOMO_COPY_BPE_PAT

DEFAULT_TOKENIZER_PATHS = (
    "/data/tokenizer/tokenizer.json",
    "/task/tokenizer/tokenizer.json",
)

CONFIG = dict(
    vocab=32768,
    bos_id=32757,
    eos_id=32758,
    hidden=1024,
    inter=2304,
    layers=12,
    heads=16,
    kv_heads=16,
    ve_heads=4,
    head_dim=64,
    rope_dim=32,
    use_holo=True,
    ve_init_std=0.02,
    ve_gate_bias_init=0.0,
    diag_beta_init=0.35,
    sliding_window_size=2048,
    full_attn_every=4,
    log_scaling_n_floor=8192,
    log_scaling_alpha=0.1,
    qk_l2_clip_threshold=16.0,
    sconv_kernel_size=4,
    sconv_init_std=0.02,
    use_post_sconv=False,
    n_layers_per_attn_res_block=4,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    loop_start=4,
    loop_end=8,
    loop_num_passes=1,
    loop_gate_rank=32,
    rope_theta=500000.0,
    rope_theta_local=10000.0,
    use_surface=False,
    use_head_surface=False,
    use_pass_ve=True,
    ve_mode="cycle5",
    use_ve_surface=True,
    logit_softcap=True,
    checkpoint_loop=False,
    eps=1e-6,
    seq_len=32768,
)


SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"


# --------------------------------------------------------------------------------------------- custom BPE tokenizer
class CopyTikTok:
    """Lossless byte-level BPE tokenizer backed by tiktoken with O(N) bit-exact UTF-8 character offsets."""

    def __init__(
        self,
        pat_str: str,
        mergeable_ranks: dict,
        special_tokens: dict,
        vocab_size: int,
        bos_id: int,
        eos_id: int,
        system_bodies: dict | None = None,
    ):
        import tiktoken

        self.pat_str = pat_str
        self.mergeable_ranks = mergeable_ranks
        self.system_bodies = {str(k): int(v) for k, v in (system_bodies or {}).items()}
        self.special_tokens = dict(special_tokens)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        max_id = max(
            max(mergeable_ranks.values()) if mergeable_ranks else 0,
            max(special_tokens.values()) if special_tokens else 0,
            max(self.system_bodies.values()) if self.system_bodies else 0,
            self.bos_id,
            self.eos_id,
        )
        self.vocab_size = max(int(vocab_size), max_id + 1)
        self._enc = tiktoken.Encoding(
            name="copy_tiktok",
            pat_str=pat_str,
            mergeable_ranks=mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        pb = [b""] * self.vocab_size
        for b_seq, idx in mergeable_ranks.items():
            pb[idx] = b_seq
        for s, idx in self.special_tokens.items():
            pb[idx] = s.encode("utf-8")
        for body, idx in self.system_bodies.items():
            pb[idx] = body.encode("utf-8")
        self._header_ids = self._enc.encode(SYSTEM_HEADER, allowed_special="all")
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int32)
        char_len = [-1] * self.vocab_size
        for idx, b in enumerate(pb):
            try:
                char_len[idx] = len(b.decode("utf-8"))
            except UnicodeDecodeError:
                char_len[idx] = -1
        self.char_len = char_len

    def _split_system(self, text: str):
        if not self.system_bodies:
            return [], text
        bos = "<|begin_of_text|>"
        start = len(bos) if text.startswith(bos) else 0
        if text.startswith(SYSTEM_HEADER, start):
            start_body = start + len(SYSTEM_HEADER)
            end = text.find("<|eot_id|>", start_body, start_body + 32780)
            if end >= 0:
                idx = self.system_bodies.get(text[start_body:end])
                if idx is not None:
                    prefix = ([self.bos_id] if start else []) + self._header_ids + [idx]
                    return prefix, text[end:]
        return [], text

    def encode(self, text: str) -> list:
        prefix, rest = self._split_system(text)
        tail = self._enc.encode(rest, allowed_special="all")
        return (prefix + tail) if prefix else tail

    def encode_native(self, text: str):
        prefix, rest = self._split_system(text)
        enc_np = getattr(self._enc, "encode_to_numpy", None)
        if enc_np is not None:
            try:
                arr = enc_np(rest, allowed_special="all")
                if not prefix:
                    return arr
                pref_np = np.asarray(prefix, dtype=arr.dtype)
                return np.concatenate((pref_np, arr))
            except UnicodeEncodeError:
                pass
        tail = self._enc.encode(rest, allowed_special="all")
        return (prefix + tail) if prefix else tail

    def encode_batch(self, texts: list, num_threads: int = 4) -> list:
        if not texts:
            return []
        if not self.system_bodies:
            return self._enc.encode_batch(texts, num_threads=max(1, int(num_threads)), allowed_special="all")
        prefs, rests = zip(*(self._split_system(t) for t in texts))
        tails = self._enc.encode_batch(list(rests), num_threads=max(1, int(num_threads)), allowed_special="all")
        return [(p + t) if p else t for p, t in zip(prefs, tails)]

    def decode(self, ids) -> str:
        n = len(ids)
        if n == 0:
            return ""
        pb = self.pb
        if n == 1:
            return pb[int(ids[0])].decode("utf-8", errors="replace")
        return b"".join(pb[int(i)] for i in ids).decode("utf-8", errors="replace")

    def token_to_id(self, s: str):
        if s in self.special_tokens:
            return self.special_tokens[s]
        return self.mergeable_ranks.get(s.encode("utf-8"))

    def token_offsets(self, text: str) -> list:
        ids = self.encode(text)
        n = len(ids)
        if n == 0:
            return []
        clen = self.char_len
        pb = self.pb
        out = [None] * n
        pos = 0
        buf = b""
        read = 0
        for i, tid in enumerate(ids):
            if not buf:
                cl = clen[tid]
                if cl >= 0:
                    end = pos + cl
                    out[i] = (pos, end)
                    pos = end
                    read = i + 1
                    continue
            buf += pb[tid]
            try:
                s = buf.decode("utf-8")
            except UnicodeDecodeError:
                continue
            end = pos + len(s)
            for j in range(read, i + 1):
                out[j] = (pos, end)
            pos = end
            buf = b""
            read = i + 1
        if read < n:
            for j in range(read, n):
                out[j] = (pos, pos)
        return out

    def save(self, path: str):
        n_merge = (max(self.mergeable_ranks.values()) + 1) if self.mergeable_ranks else 0
        ordered = [None] * n_merge
        for b_seq, idx in self.mergeable_ranks.items():
            ordered[idx] = base64.b64encode(b_seq).decode("ascii")
        payload = {
            "type": "copy_tiktok",
            "system_bodies": self.system_bodies,
            "pat_str": self.pat_str,
            "vocab_size": self.vocab_size,
            "bos_id": self.bos_id,
            "eos_id": self.eos_id,
            "special_tokens": self.special_tokens,
            "tokens_b64": ordered,
        }
        tmp = path + f".tmp.{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"))
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str):
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        mergeable_ranks = {}
        for idx, b64 in enumerate(d["tokens_b64"]):
            if b64 is not None:
                mergeable_ranks[base64.b64decode(b64)] = idx
        return cls(
            pat_str=d["pat_str"],
            mergeable_ranks=mergeable_ranks,
            special_tokens={k: int(v) for k, v in d["special_tokens"].items()},
            system_bodies=d.get("system_bodies"),
            vocab_size=int(d["vocab_size"]),
            bos_id=int(d["bos_id"]),
            eos_id=int(d["eos_id"]),
        )


_RE_GUTTER_BYTES = re.compile(rb"^(?:[\r\n]+ *)?[0-9]{1,6}\t$")


def rfc8259_escape_bytes(b: bytes) -> bytes:
    out = bytearray()
    for ch in b:
        if ch == 92:
            out.extend(b"\\\\")
        elif ch == 34:
            out.extend(b'\\"')
        elif ch == 10:
            out.extend(b"\\n")
        elif ch == 13:
            out.extend(b"\\r")
        elif ch == 9:
            out.extend(b"\\t")
        else:
            out.append(ch)
    return bytes(out)


def build_transducer_conjugate_tables(tok, vocab_size: int):
    phi_train = np.full(vocab_size, -1, dtype=np.int64)
    bij_lut = np.full(vocab_size, -1, dtype=np.int64)
    canon_lut = np.arange(vocab_size, dtype=np.int64)
    stats = {"n_bij_pairs": 0, "n_sec_escape": 0, "n_gutter_trans": 0}
    if not isinstance(tok, CopyTikTok):
        return phi_train, bij_lut, canon_lut, stats

    specials_set = set(tok.special_tokens.values())
    mr = tok.mergeable_ranks

    fwd_edges = {}
    escaped_targets = set()
    for b_seq, tid in mr.items():
        if tid < 0 or tid >= vocab_size or tid in specials_set or not b_seq:
            continue
        b_esc = rfc8259_escape_bytes(b_seq)
        if b_esc != b_seq:
            dst = mr.get(b_esc, -1)
            if 0 <= dst < vocab_size and dst != tid and dst not in specials_set:
                fwd_edges[int(tid)] = int(dst)
                escaped_targets.add(int(dst))

    n_bij = 0
    for src, dst in sorted(fwd_edges.items()):
        if src not in escaped_targets:
            if bij_lut[src] < 0 and bij_lut[dst] < 0:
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


def resolve_tokenizer_path(*extra_candidates) -> str:
    candidates = list(extra_candidates)
    env_tok = os.environ.get("NANOTB_TOKENIZER")
    if env_tok:
        candidates.append(env_tok)
    candidates.extend(DEFAULT_TOKENIZER_PATHS)
    for p in candidates:
        if not p:
            continue
        if os.path.isdir(p):
            p = os.path.join(p, "tokenizer.json")
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"Could not find tokenizer.json in candidates: {candidates}")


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


def rope_tables(T: int, head_dim: int, theta: float, device: torch.device):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    freqs = torch.outer(torch.arange(T, device=device, dtype=torch.float32), inv_freq)
    emb = torch.cat([freqs, freqs], -1)
    return emb.cos(), emb.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    xf = x.float()
    rot = torch.cat([-xf[..., d:], xf[..., :d]], -1)
    return (xf * cos[:, None] + rot * sin[:, None]).to(x.dtype)


# --------------------------------------------------------------------------------------------- document indexing
def doc_boundaries(ids_2d: torch.Tensor, eos_id: int = EOS_ID):
    """ids [B, T] (CPU or GPU) -> cu_seqlens int32 over flattened B*T tokens (new doc at window start and after eos_id)."""
    B, T = ids_2d.shape
    starts = torch.zeros(B, T, dtype=torch.bool, device=ids_2d.device)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    pos = torch.nonzero(starts.flatten()).flatten().to(torch.int32)
    cu = torch.cat([pos, torch.tensor([B * T], dtype=torch.int32, device=ids_2d.device)])
    max_len = int((cu[1:] - cu[:-1]).max())
    return cu, max_len


def build_doc_meta(cu_seqlens: torch.Tensor, n_tokens: int, n_floor: int, alpha: float):
    """Precompute per-token document bounds, doc_pos, log-position scale, and 3-lag same-document masks without host sync."""
    device = cu_seqlens.device
    idx = torch.arange(n_tokens, device=device, dtype=torch.int32)
    if cu_seqlens.numel() == 2:
        doc_start = torch.zeros_like(idx)
        doc_end = torch.full_like(idx, n_tokens)
        doc_pos = idx
    else:
        lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).long()
        seg = torch.repeat_interleave(lengths, output_size=n_tokens)
        doc_start = cu_seqlens[seg]
        doc_end = cu_seqlens[seg + 1]
        doc_pos = idx - doc_start
    log_scale = 1.0 + alpha * torch.log(((doc_pos + 1).float() / float(n_floor)).clamp(min=1.0))
    doc_keep = doc_pos > 0
    log_pos = torch.log1p(doc_pos.float())
    same1 = (doc_pos[1:] >= 1).float().unsqueeze(-1) if n_tokens > 1 else idx.new_zeros((0, 1), dtype=torch.float32)
    same2 = (doc_pos[2:] >= 2).float().unsqueeze(-1) if n_tokens > 2 else idx.new_zeros((0, 1), dtype=torch.float32)
    same3 = (doc_pos[3:] >= 3).float().unsqueeze(-1) if n_tokens > 3 else idx.new_zeros((0, 1), dtype=torch.float32)
    return doc_start, doc_end, doc_pos, log_scale, same1, same2, same3, doc_keep, log_pos


# --------------------------------------------------------------------------------------------- causal short convs
def static_sconv(x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor):
    """4-tap causal depthwise conv + scaled residual `(conv(x) + x) / sqrt(5)`, isolated at document boundaries."""
    xf = x.float()
    wf = w3.squeeze(1).float()
    y = xf * wf[0]
    if xf.shape[0] > 1:
        y1 = F.pad(xf[:-1] * same1, (0, 0, 1, 0))
        y = y + y1 * wf[1]
    if xf.shape[0] > 2:
        y2 = F.pad(xf[:-2] * same2, (0, 0, 2, 0))
        y = y + y2 * wf[2]
    if xf.shape[0] > 3:
        y3 = F.pad(xf[:-3] * same3, (0, 0, 3, 0))
        y = y + y3 * wf[3]
    return ((y + xf) * (1.0 / math.sqrt(5.0))).to(x.dtype)


def dynamic_sconv(
    x: torch.Tensor,
    dyn_in: torch.Tensor,
    static_w3: torch.Tensor,
    w_proj: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    num_heads: int,
):
    """4-tap dynamic causal short conv `(dyn_conv(x, dyn_in) + x) / sqrt(9)` for full-attention K/V, isolated per doc."""
    N, C = x.shape
    hd = C // num_heads
    dt = torch.bfloat16 if dyn_in.is_cuda else dyn_in.dtype
    xf = x.float()
    dyn_w = F.linear(dyn_in.to(dt), w_proj.to(dt)).float().view(N, num_heads, 4).permute(2, 0, 1).contiguous().unsqueeze(-1)
    st_w = static_w3.squeeze(1).float().view(4, 1, num_heads, hd)
    w = (st_w + dyn_w).reshape(4, N, C)
    y = xf * w[0]
    if N > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * w[1]
    if N > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * w[2]
    if N > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * w[3]
    return ((y + xf) * (1.0 / 3.0)).to(x.dtype)


# --------------------------------------------------------------------------------------------- SM90 FA3 varlen attn
_FA3_CAPS = {}


class _EnsureContigGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x

    @staticmethod
    def backward(ctx, dout):
        return dout if dout.is_contiguous() else dout.contiguous()


def get_fa3_caps(H: int, KV: int, hd: int):
    dev_idx = torch.cuda.current_device() if torch.cuda.is_available() else -1
    key = (dev_idx, int(H), int(KV), int(hd))
    if key in _FA3_CAPS:
        return _FA3_CAPS[key]
    if not torch.cuda.is_available():
        _FA3_CAPS[key] = (None, False, False)
        return _FA3_CAPS[key]
    try:
        major, _ = torch.cuda.get_device_capability()
        if major != 9:
            _FA3_CAPS[key] = (None, False, False)
            return _FA3_CAPS[key]
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        from kernels import get_kernel
        try:
            mod = get_kernel("kernels-community/flash-attn3", version=1)
        except Exception:
            if "HF_HOME" not in os.environ:
                for cand in (
                    "<root>/cache/huggingface",
                    "/root/.cache/huggingface",
                    "/tmp/huggingface",
                ):
                    if os.path.isdir(cand):
                        os.environ["HF_HOME"] = cand
                        break
            mod = get_kernel("kernels-community/flash-attn3", version=1)
        sig = inspect.signature(mod.flash_attn_varlen_func)
        has_win_arg = "window_size" in sig.parameters
        dev = torch.device("cuda", torch.cuda.current_device())
        with torch.enable_grad():
            qp = torch.randn(128, H, hd, device=dev, dtype=torch.bfloat16, requires_grad=True)
            kp = torch.randn(128, KV, hd, device=dev, dtype=torch.bfloat16, requires_grad=True)
            vp = torch.randn(128, KV, hd, device=dev, dtype=torch.bfloat16, requires_grad=True)
            cu = torch.tensor([0, 64, 128], device=dev, dtype=torch.int32)
            glob_ok, win_ok = False, False
            try:
                o = mod.flash_attn_varlen_func(qp, kp, vp, cu, cu, 64, 64, causal=True)
                o = o[0] if isinstance(o, tuple) else o
                torch.autograd.grad(o, (qp, kp, vp), grad_outputs=torch.ones_like(o))
                glob_ok = True
            except Exception:
                glob_ok = False
            if glob_ok and has_win_arg:
                try:
                    o2 = mod.flash_attn_varlen_func(qp, kp, vp, cu, cu, 64, 64, causal=True, window_size=(32, 0))
                    o2 = o2[0] if isinstance(o2, tuple) else o2
                    torch.autograd.grad(o2, (qp, kp, vp), grad_outputs=torch.ones_like(o2))
                    win_ok = True
                except Exception:
                    win_ok = False
        _FA3_CAPS[key] = (mod if glob_ok else None, glob_ok, win_ok)
    except Exception:
        _FA3_CAPS[key] = (None, False, False)
    return _FA3_CAPS[key]


class _FA2VarlenFallback(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, cu_seqlens, max_seqlen: int, window: int):
        wl = int(window - 1) if window > 0 else None
        wr = 0 if window > 0 else None
        out, lse, rng_state, _, _ = torch.ops.aten._flash_attention_forward(
            q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen,
            0.0, True, False, window_size_left=wl, window_size_right=wr,
        )
        ctx.save_for_backward(q, k, v, out, lse, cu_seqlens, rng_state)
        ctx.max_seqlen = max_seqlen
        ctx.wl = wl
        ctx.wr = wr
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, out, lse, cu_seqlens, rng_state = ctx.saved_tensors
        dout = dout.contiguous()
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        torch.ops.aten._flash_attention_backward(
            dout, q, k, v, out, lse, dq, dk, dv,
            cu_seqlens, cu_seqlens, ctx.max_seqlen, ctx.max_seqlen,
            0.0, True, rng_state, None, None,
            window_size_left=ctx.wl, window_size_right=ctx.wr,
        )
        return dq, dk, dv, None, None, None


def _cpu_varlen_causal_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu_seqlens: torch.Tensor, window: int):
    """Exact f32-accumulated varlen causal + sliding-window attention fallback for CPU preflight and CPU scoring."""
    enable_gqa = q.shape[1] != k.shape[1]
    outs = []
    idx64 = torch.arange(64, device=q.device)
    cu = cu_seqlens.tolist()
    for i in range(len(cu) - 1):
        a, b = cu[i], cu[i + 1]
        L = b - a
        if L <= 0:
            continue
        pad = (-L) % 64
        Lp = L + pad
        qs = F.pad(q[a:b].transpose(0, 1).unsqueeze(0).float(), (0, 0, 0, pad))
        ks = F.pad(k[a:b].transpose(0, 1).unsqueeze(0).float(), (0, 0, 0, pad))
        vs = F.pad(v[a:b].transpose(0, 1).unsqueeze(0).float(), (0, 0, 0, pad))
        tiles = []
        for t0 in range(0, Lp, 64):
            t1 = t0 + 64
            q_idx = (t0 + idx64)[:, None]
            k0 = max(0, t0 - window + 1) if window > 0 else 0
            k_idx = torch.arange(k0, t1, device=q.device)[None, :]
            dist = q_idx - k_idx
            mask = dist >= 0
            if window > 0:
                mask = mask & (dist < window)
            ot = F.scaled_dot_product_attention(
                qs[:, :, t0:t1], ks[:, :, k0:t1], vs[:, :, k0:t1],
                attn_mask=mask, enable_gqa=enable_gqa,
            )
            tiles.append(ot)
        os_ = torch.cat(tiles, dim=2)
        outs.append(os_[0, :, :L, :].transpose(0, 1).to(q.dtype))
    return torch.cat(outs, dim=0) if outs else q.new_empty((0, q.shape[1], v.shape[2]))


def _fa3_varlen_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int, window: int):
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    if q.is_cuda:
        H, KV, hd = q.shape[1], k.shape[1], q.shape[2]
        fa3_mod, glob_ok, win_ok = get_fa3_caps(H, KV, hd)
        if window > 0:
            if fa3_mod is not None and win_ok:
                out = fa3_mod.flash_attn_varlen_func(
                    q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen,
                    causal=True, window_size=(int(window - 1), 0),
                )
                out = out[0] if isinstance(out, tuple) else out
                return _EnsureContigGrad.apply(out)
        else:
            if fa3_mod is not None and glob_ok:
                out = fa3_mod.flash_attn_varlen_func(
                    q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen,
                    causal=True,
                )
                out = out[0] if isinstance(out, tuple) else out
                return _EnsureContigGrad.apply(out)
        return _EnsureContigGrad.apply(_FA2VarlenFallback.apply(q, k, v, cu_seqlens, int(max_seqlen), int(window)))
    return _cpu_varlen_causal_attn(q, k, v, cu_seqlens, int(window))


# ---------------------------------------------------------------------------- Block AttnRes & Cross-Pass Message Gate
def _block_attn_res_impl(normed_blocks: list[torch.Tensor], partial: torch.Tensor, query: torch.Tensor, eps: float):
    """`Inkling2LoopBlockAttentionResidual` without materializing `[N, K, D]` FP32 stacks on every sublayer."""
    p_norm = unweighted_rms_norm_f32(partial, eps)
    D = p_norm.shape[-1]
    scale = D ** -0.5
    states = [*normed_blocks, p_norm]
    if query.ndim == 1:
        qf = query.float() * scale
        scores = torch.stack([(s.float() * qf).sum(dim=-1) for s in states], dim=-1)
        probs = F.softmax(scores, dim=-1)
        out = probs[:, 0:1] * states[0].float()
        for k in range(1, len(states)):
            out = out + probs[:, k:k + 1] * states[k].float()
        return out
    q2 = query.squeeze(1).float() * scale
    scores = torch.stack([F.linear(s.float(), q2) for s in states], dim=-1)
    probs = F.softmax(scores, dim=-1)
    out = probs[:, :, 0:1] * states[0].float().unsqueeze(1)
    for k in range(1, len(states)):
        out = out + probs[:, :, k:k + 1] * states[k].float().unsqueeze(1)
    return out.unbind(1)


def message_attn_res_all(prev_normed_blocks: list[torch.Tensor], prev_hidden: torch.Tensor, queries: torch.Tensor, eps: float):
    """`Inkling2LoopMessageAttentionResidual` across all loop layers for one pass via `[N, LQ, K] @ [N, K, D]` bmm."""
    dt = torch.bfloat16 if prev_hidden.is_cuda else prev_hidden.dtype
    p_norm = unweighted_rms_norm_f32(prev_hidden, eps)
    stack_states = torch.stack([*(s.float() for s in prev_normed_blocks), p_norm], dim=1)
    D = p_norm.shape[-1]
    L_loop, Q_num, _ = queries.shape
    qf = queries.float().reshape(L_loop * Q_num, D) * (D ** -0.5)
    scores = torch.matmul(stack_states, qf.t()).transpose(1, 2)
    probs = F.softmax(scores, dim=-1)
    out = torch.bmm(probs, stack_states).to(dt)
    return out.permute(1, 0, 2).reshape(L_loop, Q_num, -1, D)


def _msg_gate_fn(
    h: torch.Tensor,
    m: torch.Tensor,
    w_down: torch.Tensor,
    w_forget: torch.Tensor,
    w_msg: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    dt = torch.bfloat16 if h.is_cuda else torch.float32
    hf, mf = h.float(), m.float()
    nh = F.rms_norm(hf, (hf.shape[-1],), eps=eps).to(dt)
    nm = F.rms_norm(mf, (mf.shape[-1],), eps=eps).to(dt)
    g = F.linear(torch.cat([nh, nm], dim=-1), w_down.to(dt)).float()
    fg = torch.tanh(F.linear(g, w_forget.float()))
    mg = torch.tanh(F.linear(g, w_msg.float()))
    return (1.0 - fg) * hf + mg * mf


_BLOCK_AR = inkling_attnres.block_attn_res
dynamic_sconv = inkling_sconv.dynamic_sconv
_MSG_GATE = _msg_gate_fn


class MessageGate(nn.Module):
    """`Inkling2LoopMessageGate`: `(1 - tanh(W_forget(g))) * h + tanh(W_msg(g)) * m` with rank-`gate_rank` bottleneck."""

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
    cos: torch.Tensor,
    sin: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    qk_clip: float,
    eps: float,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    q_raw = F.linear(q_in, wq.to(dt)).view(N, H, hd)
    q = apply_rope(scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip), cos, sin)

    k_raw = F.linear(k_in, wk.to(dt))
    k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
    k = apply_rope(l2_clip(k_conv, qk_clip), cos, sin)

    v_raw = F.linear(v_in, wv.to(dt))
    if ve is not None:
        ve_g = 2.0 * torch.sigmoid(F.linear(v_in[:, :32], ve_gw.to(dt), ve_gb.to(dt)))
        v_raw = (
            v_raw.view(N, KV, hd) + (ve_g.unsqueeze(-1) * ve.to(dt).view(N, KV, hd)).to(dt)
        ).view(N, KV * hd)
    v_conv = static_sconv(v_raw, v_sconv_w, same1, same2, same3).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(dt)
    return q, k, v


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
    cos: torch.Tensor,
    sin: torch.Tensor,
    log_scale: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    qk_clip: float,
    eps: float,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    ls = log_scale[:, None, None]
    q_raw = F.linear(q_in, wq.to(dt)).view(N, H, hd)
    q_clip = scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip)
    q = (apply_rope(q_clip, cos, sin).float() * ls).to(dt)

    k_raw = F.linear(k_in, wk.to(dt))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = apply_rope(l2_clip(k_conv, qk_clip), cos, sin)

    v_raw = F.linear(v_in, wv.to(dt))
    if ve is not None:
        ve_g = 2.0 * torch.sigmoid(F.linear(v_in[:, :32], ve_gw.to(dt), ve_gb.to(dt)))
        v_raw = (
            v_raw.view(N, KV, hd) + (ve_g.unsqueeze(-1) * ve.to(dt).view(N, KV, hd)).to(dt)
        ).view(N, KV * hd)
    v_conv = dynamic_sconv(v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(dt)
    return q, k, v


def _holo_sliding_pre(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    wq: torch.Tensor,
    q_scale: torch.Tensor,
    wk: torch.Tensor,
    k_scale: torch.Tensor,
    wv: torch.Tensor,
    ve: torch.Tensor | None,
    ve_gw: torch.Tensor | None,
    ve_gb: torch.Tensor | None,
    atom_q: torch.Tensor,
    atom_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    H: int,
    KV: int,
    VE_KV: int,
    hd: int,
    eps: float,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    q_sz = H // 4
    q_raw = F.linear(q_in, wq.to(dt)).view(N, H, hd)
    k_raw = F.linear(k_in, wk.to(dt)).view(N, KV, hd)
    v_raw = F.linear(v_in, wv.to(dt)).view(N, KV, hd)

    qf = unweighted_rms_norm_f32(q_raw, eps) * q_scale.view(1, H, hd).float()
    kf = unweighted_rms_norm_f32(k_raw, eps) * k_scale.view(1, KV, hd).float()
    q_lo = apply_rope(qf[:, :, :32], cos, sin).float()
    k_lo = apply_rope(kf[:, :, :32], cos, sin).float()
    q_hi = qf[:, :, 32:]
    k_hi = kf[:, :, 32:]

    if ve is not None:
        if VE_KV == H:
            ve_h = ve.view(N, H, hd).float()
        else:
            ve_h = ve.view(N, VE_KV, 1, hd).expand(N, VE_KV, H // VE_KV, hd).reshape(N, H, hd).float()
        ve_atom = ve_h[:, q_sz:, :32] + ve_h[:, q_sz:, 32:]
        q_hi = torch.cat(
            [q_hi[:, :q_sz, :], q_hi[:, q_sz:, :] + atom_q[q_sz:].view(1, H - q_sz, 1).float() * ve_atom],
            dim=1,
        )
        k_hi = torch.cat(
            [k_hi[:, :q_sz, :], k_hi[:, q_sz:, :] + atom_k[q_sz:].view(1, KV - q_sz, 1).float() * ve_atom],
            dim=1,
        )
        sig = torch.sigmoid(F.linear(v_in[:, :32], ve_gw.to(dt), ve_gb.to(dt)).float()).unsqueeze(-1)
        v = (2.0 * (1.0 - sig) * v_raw.float() + 2.0 * sig * ve_h).to(dt)
    else:
        v = v_raw

    q_pre = torch.cat([q_lo, q_hi], dim=-1).to(dt)
    k_pre = torch.cat([k_lo, k_hi], dim=-1).to(dt)
    return q_pre, k_pre, v


def _holo_full_pre(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    wq: torch.Tensor,
    q_scale: torch.Tensor,
    wk: torch.Tensor,
    k_scale: torch.Tensor,
    wv: torch.Tensor,
    ve: torch.Tensor | None,
    ve_gw: torch.Tensor | None,
    ve_gb: torch.Tensor | None,
    atom_q: torch.Tensor,
    atom_k: torch.Tensor,
    ss_gain: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    log_scale: torch.Tensor,
    log_pos: torch.Tensor,
    H: int,
    KV: int,
    VE_KV: int,
    hd: int,
    eps: float,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    q_sz = H // 4
    q_raw = F.linear(q_in, wq.to(dt)).view(N, H, hd)
    k_raw = F.linear(k_in, wk.to(dt)).view(N, KV, hd)
    v_raw = F.linear(v_in, wv.to(dt)).view(N, KV, hd)

    qf = unweighted_rms_norm_f32(q_raw, eps) * q_scale.view(1, H, hd).float()
    kf = unweighted_rms_norm_f32(k_raw, eps) * k_scale.view(1, KV, hd).float()
    q_scale_m = (1.0 + log_pos[:, None, None] * ss_gain.view(1, H, 1).float()) * log_scale[:, None, None]
    q_lo = apply_rope(qf[:, :, :32], cos, sin).float() * q_scale_m
    k_lo = apply_rope(kf[:, :, :32], cos, sin).float()
    q_hi = qf[:, :, 32:]
    k_hi = kf[:, :, 32:]

    if ve is not None:
        if VE_KV == H:
            ve_h = ve.view(N, H, hd).float()
        else:
            ve_h = ve.view(N, VE_KV, 1, hd).expand(N, VE_KV, H // VE_KV, hd).reshape(N, H, hd).float()
        ve_atom = ve_h[:, q_sz:, :32] + ve_h[:, q_sz:, 32:]
        q_hi_scan = q_hi[:, q_sz:, :] + atom_q[q_sz:].view(1, H - q_sz, 1).float() * ve_atom
        k_hi_scan = k_hi[:, q_sz:, :] + atom_k[q_sz:].view(1, KV - q_sz, 1).float() * ve_atom
        sig = torch.sigmoid(F.linear(v_in[:, :32], ve_gw.to(dt), ve_gb.to(dt)).float()).unsqueeze(-1)
        v = (2.0 * (1.0 - sig) * v_raw.float() + 2.0 * sig * ve_h).to(dt)
    else:
        q_hi_scan = q_hi[:, q_sz:, :]
        k_hi_scan = k_hi[:, q_sz:, :]
        v = v_raw

    q_hi = torch.cat([q_hi[:, :q_sz, :] * q_scale_m[:, :q_sz, :], q_hi_scan], dim=1)
    k_hi = torch.cat([k_hi[:, :q_sz, :], k_hi_scan], dim=1)

    q_pre = torch.cat([q_lo, q_hi], dim=-1).to(dt)
    k_pre = torch.cat([k_lo, k_hi], dim=-1).to(dt)
    return q_pre, k_pre, v


def _attn_out_and_sconv(
    attn_out: torch.Tensor,
    v: torch.Tensor | None,
    q_in: torch.Tensor,
    wo_gate: torch.Tensor,
    diag_beta: torch.Tensor | None,
    wo: torch.Tensor,
    pa_sconv_w: torch.Tensor | None,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    if diag_beta is not None and v is not None:
        gate = 2.0 * torch.sigmoid(F.linear(q_in, wo_gate.to(dt)).float())
        av = attn_out.float() + diag_beta.view(1, -1, 1).float() * v.float()
        gated = (av.reshape(N, -1) * gate).to(dt)
    else:
        gate = torch.sigmoid(F.linear(q_in, wo_gate.to(dt)).float())
        gated = (attn_out.reshape(N, -1).float() * gate).to(dt)
    proj = F.linear(gated, wo.to(dt))
    if pa_sconv_w is None:
        return proj.float()
    return static_sconv(proj, pa_sconv_w, same1, same2, same3).float()


def _mlp_and_sconv(
    mlp_in_f32: torch.Tensor,
    ln_w: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    pm_sconv_w: torch.Tensor | None,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    eps: float,
):
    dt = torch.bfloat16 if mlp_in_f32.is_cuda else torch.float32
    h = rms_norm_f32(mlp_in_f32, ln_w, eps).to(dt)
    gate = F.linear(h, wg.to(dt)).float()
    up = F.linear(h, wu.to(dt)).float()
    act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(dt)
    out = F.linear(act, wd.to(dt))
    if pm_sconv_w is None:
        return out.float()
    return static_sconv(out, pm_sconv_w, same1, same2, same3).float()


_SLIDE_PRE = _sliding_attn_pre
_FULL_PRE = _full_attn_pre
_HOLO_SLIDE_PRE = _holo_sliding_pre
_HOLO_FULL_PRE = _holo_full_pre
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_and_sconv


def compile_blocks(**kw):
    """Compile the fixed-shape dense projection/norm/gate stages; FA3 varlen and Holo scan run directly."""
    global _SLIDE_PRE, _FULL_PRE, _HOLO_SLIDE_PRE, _HOLO_FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE
    _SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _HOLO_SLIDE_PRE = torch.compile(_holo_sliding_pre, **kw)
    _HOLO_FULL_PRE = torch.compile(_holo_full_pre, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _MLP_POST = torch.compile(_mlp_and_sconv, **kw)
    _MSG_GATE = torch.compile(_msg_gate_fn, **kw)


def uncompile_blocks():
    """Restore eager block callables so variable-length or post-loop eval never triggers Inductor recompiles."""
    global _SLIDE_PRE, _FULL_PRE, _HOLO_SLIDE_PRE, _HOLO_FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE
    _SLIDE_PRE = _sliding_attn_pre
    _FULL_PRE = _full_attn_pre
    _HOLO_SLIDE_PRE = _holo_sliding_pre
    _HOLO_FULL_PRE = _holo_full_pre
    _ATTN_POST = _attn_out_and_sconv
    _MLP_POST = _mlp_and_sconv
    _MSG_GATE = _msg_gate_fn


class _EagerBlocksCtx:
    def __enter__(self):
        global _SLIDE_PRE, _FULL_PRE, _HOLO_SLIDE_PRE, _HOLO_FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE
        self._saved = (_SLIDE_PRE, _FULL_PRE, _HOLO_SLIDE_PRE, _HOLO_FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE)
        uncompile_blocks()
        return self

    def __exit__(self, exc_type, exc, tb):
        global _SLIDE_PRE, _FULL_PRE, _HOLO_SLIDE_PRE, _HOLO_FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE
        _SLIDE_PRE, _FULL_PRE, _HOLO_SLIDE_PRE, _HOLO_FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE = self._saved
        return False


def eager_blocks():
    return _EagerBlocksCtx()


class Block(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        VE_KV = int(c.get("ve_heads", KV))
        sconv = c["sconv_kernel_size"]
        full_every = max(1, int(c.get("full_attn_every", 6)))
        self.layer_idx = layer_idx
        self.is_sliding = ((layer_idx + 1) % full_every != 0)
        self.is_loop_layer = (int(c["loop_num_passes"]) > 1) and (c["loop_start"] <= layer_idx < c["loop_end"])
        self.is_block_boundary = (layer_idx % c["n_layers_per_attn_res_block"] == 0)
        self.use_holo = bool(c.get("use_holo", False))
        self.use_post_sconv = bool(c.get("use_post_sconv", False))
        self.H, self.KV, self.VE_KV, self.hd = H, KV, VE_KV, hd
        self.window = c["sliding_window_size"]
        self.qk_clip = c["qk_l2_clip_threshold"]
        self.gate_cap = c["mlp_gate_softcap"]
        self.up_cap = c["mlp_up_softcap"]
        self.eps = c["eps"]

        if self.use_holo:
            assert KV == H and hd == 64 and H % 4 == 0 and H % VE_KV == 0

        # Block Attention Residual queries (1-D or 3-D so Adam updates them from 0.0, never MuonH)
        if layer_idx > 0:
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
        if self.use_holo:
            self.k_scale = nn.Parameter(torch.ones(KV * hd))
            self.diag_beta = nn.Parameter(torch.full((H,), float(c.get("diag_beta_init", 0.35))))
            q_sz = H // 4
            t_log, t_at = torch.zeros(H), torch.zeros(H)
            for qi, g in enumerate((0.35, 0.65, 0.82)):
                sl = slice((qi + 1) * q_sz, (qi + 2) * q_sz)
                t_log[sl] = math.log((g / 0.90) / (1.0 - g / 0.90))
                t_at[sl] = 0.25
            self.holo_logit = nn.Parameter(t_log)
            self.holo_scale_q = nn.Parameter(torch.ones(H))
            self.holo_scale_k = nn.Parameter(torch.ones(H))
            self.atom_q = nn.Parameter(t_at.clone())
            self.atom_k = nn.Parameter(t_at.clone())
            if self.is_sliding:
                self.register_parameter("ss_gain", None)
            else:
                self.ss_gain = nn.Parameter(torch.zeros(H))
        else:
            self.register_parameter("k_scale", None)
            self.register_parameter("diag_beta", None)
            self.register_parameter("ss_gain", None)
            if self.is_sliding:
                self.k_sconv = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
                self.v_sconv = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
            else:
                self.k_sconv_static = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
                self.k_sconv_proj = nn.Linear(D, KV * sconv, bias=False)
                self.v_sconv_static = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
                self.v_sconv_proj = nn.Linear(D, KV * sconv, bias=False)
        self.o_gate_proj = nn.Linear(D, H * hd, bias=False)
        self.o_proj = nn.Linear(H * hd, D, bias=False)

        if self.use_post_sconv:
            self.post_attn_sconv = nn.Parameter(torch.zeros(sconv, 1, D))
            self.post_mlp_sconv = nn.Parameter(torch.zeros(sconv, 1, D))
        else:
            self.register_parameter("post_attn_sconv", None)
            self.register_parameter("post_mlp_sconv", None)

        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)

        if self.is_loop_layer:
            self.q_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.k_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.v_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.mlp_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        normed_blocks: list[torch.Tensor],
        messages,
        meta,
        ve: torch.Tensor | None = None,
        ve_gw: torch.Tensor | None = None,
        ve_gb: torch.Tensor | None = None,
    ):
        (
            doc_start, doc_end, log_scale, same1, same2, same3, doc_keep, log_pos,
            cu_seqlens, max_seqlen, cos_loc, sin_loc, cos_glob, sin_glob,
        ) = meta
        dtype = hidden_states.dtype
        block_residual = hidden_states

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
            if self.use_holo:
                q_pre, k_pre, v = _HOLO_SLIDE_PRE(
                    q_in, k_in, v_in,
                    self.q_proj.weight, self.q_scale,
                    self.k_proj.weight, self.k_scale,
                    self.v_proj.weight,
                    ve, ve_gw, ve_gb,
                    self.atom_q, self.atom_k,
                    cos_loc, sin_loc,
                    self.H, self.KV, self.VE_KV, self.hd, self.eps,
                )
                q, k = inkling_holo.holo_scan(
                    q_pre, k_pre, doc_keep, log_pos,
                    self.holo_logit, self.holo_scale_q, self.holo_scale_k, None,
                )
            else:
                q, k, v = _SLIDE_PRE(
                    q_in, k_in, v_in,
                    self.q_proj.weight, self.q_scale,
                    self.k_proj.weight, self.k_sconv,
                    self.v_proj.weight, self.v_sconv,
                    ve, ve_gw, ve_gb,
                    cos_loc, sin_loc,
                    same1, same2, same3,
                    self.H, self.KV, self.hd, self.qk_clip, self.eps,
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
            if self.use_holo:
                q_pre, k_pre, v = _HOLO_FULL_PRE(
                    q_in, k_in, v_in,
                    self.q_proj.weight, self.q_scale,
                    self.k_proj.weight, self.k_scale,
                    self.v_proj.weight,
                    ve, ve_gw, ve_gb,
                    self.atom_q, self.atom_k, self.ss_gain,
                    cos_glob, sin_glob, log_scale, log_pos,
                    self.H, self.KV, self.VE_KV, self.hd, self.eps,
                )
                q, k = inkling_holo.holo_scan(
                    q_pre, k_pre, doc_keep, log_pos,
                    self.holo_logit, self.holo_scale_q, self.holo_scale_k, self.ss_gain,
                )
            else:
                q, k, v = _FULL_PRE(
                    q_in, k_in, v_in,
                    self.q_proj.weight, self.q_scale,
                    self.k_proj.weight, self.k_sconv_static, self.k_sconv_proj.weight,
                    self.v_proj.weight, self.v_sconv_static, self.v_sconv_proj.weight,
                    ve, ve_gw, ve_gb,
                    cos_glob, sin_glob, log_scale, same1, same2, same3,
                    self.H, self.KV, self.hd, self.qk_clip, self.eps,
                )

        attn_out = _fa3_varlen_attn(
            q, k, v, cu_seqlens, max_seqlen,
            window=self.window if self.is_sliding else -1,
        )

        a_f32 = _ATTN_POST(
            attn_out, (v if self.use_holo else None), q_in,
            self.o_gate_proj.weight, self.diag_beta, self.o_proj.weight,
            self.post_attn_sconv, same1, same2, same3,
        )
        if self.is_block_boundary:
            normed_br = unweighted_rms_norm_f32(block_residual, self.eps).to(dtype)
            mlp_blocks = [*normed_blocks, normed_br]
            residual = a_f32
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
            self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap, self.eps,
        )
        return (residual + m_f32).to(dtype), normed_br


class Inkling2Mini(nn.Module):
    def __init__(self, c=CONFIG):
        super().__init__()
        self.c = dict(CONFIG, **c)
        assert self.c["loop_start"] > 0 and self.c["loop_start"] % self.c["n_layers_per_attn_res_block"] == 0
        assert self.c["loop_end"] % self.c["n_layers_per_attn_res_block"] == 0
        assert self.c["loop_num_passes"] >= 1
        assert self.c["heads"] % self.c["kv_heads"] == 0
        D = self.c["hidden"]
        num_loop = self.c["loop_end"] - self.c["loop_start"]
        self.embed = nn.Embedding(self.c["vocab"], D)
        self.embed_norm = nn.Parameter(torch.ones(D))
        self.layers = nn.ModuleList([Block(self.c, i) for i in range(self.c["layers"])])
        if int(self.c["loop_num_passes"]) > 1:
            self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
        else:
            self.register_parameter("message_queries", None)
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, self.c["vocab"], bias=False)

        self.use_holo = bool(self.c.get("use_holo", False))
        self.use_surface = bool(self.c.get("use_surface", False))
        self.use_head_surface = bool(self.c.get("use_head_surface", False))
        self.use_pass_ve = bool(self.c.get("use_pass_ve", False))
        self.ve_mode = str(self.c.get("ve_mode", "cycle5"))
        self.use_ve_surface = bool(self.c.get("use_ve_surface", True)) and self.use_surface
        self.c["use_ve_surface"] = self.use_ve_surface
        self.logit_softcap = bool(self.c.get("logit_softcap", False))

        if self.use_pass_ve:
            H, KV, hd = int(self.c["heads"]), int(self.c["kv_heads"]), int(self.c["head_dim"])
            VE_KV = int(self.c.get("ve_heads", KV))
            self.c["ve_heads"] = VE_KV
            n_gate_heads = H if self.use_holo else KV
            n_p_cfg = int(self.c["loop_num_passes"])
            n_pre_ve = int(self.c["loop_start"]) if self.use_holo else max(0, int(self.c["loop_start"]) - 1)
            n_core_ve = n_p_cfg * num_loop
            n_coda_ve = int(self.c["layers"]) - int(self.c["loop_end"])
            n_ve_visits = n_pre_ve + n_core_ve + n_coda_ve
            if self.ve_mode == "cycle5":
                n_ve_banks = min(5, max(1, n_ve_visits))
            elif self.ve_mode == "pass":
                n_ve_banks = n_p_cfg + 2
            elif self.ve_mode == "shared":
                n_ve_banks = 3
            elif self.ve_mode == "single":
                n_ve_banks = 1
            else:
                raise ValueError(f"Unknown ve_mode={self.ve_mode!r}")
            # Stored on top-level module outside `self.layers` so `HybridMuonH` routes `ve_embeds` to AdamW(wd_emb)
            # and `ve_gate_w`/`ve_gate_b` to AdamW(wd=0.0), never MuonH `norm_preserving`.
            self.ve_embeds = nn.ModuleList([nn.Embedding(self.c["vocab"], VE_KV * hd) for _ in range(n_ve_banks)])
            self.ve_gate_w = nn.Parameter(torch.zeros(n_ve_visits, n_gate_heads, 32))
            self.ve_gate_b = nn.Parameter(torch.zeros(n_ve_visits, n_gate_heads))
        else:
            self.ve_embeds = None
            self.register_parameter("ve_gate_w", None)
            self.register_parameter("ve_gate_b", None)

        self.register_buffer("surface_rows", torch.zeros(self.c["vocab"], 3, dtype=torch.long), persistent=False)
        self.emb_drop_p = 0.0
        self._rope_cache = {}

    def _get_rope(self, max_len: int, device: torch.device, theta: float | None = None):
        cap = max(int(self.c["seq_len"]), int(max_len), 64)
        th = float(self.c["rope_theta"] if theta is None else theta)
        r_dim = int(self.c.get("rope_dim", 32)) if self.use_holo else int(self.c["head_dim"])
        key = (device, cap, r_dim, th)
        cached = self._rope_cache.get(key)
        if cached is None:
            cached = rope_tables(cap, r_dim, th, device)
            self._rope_cache[key] = cached
        return cached

    @torch.no_grad()
    def init_weights(self, seed: int):
        g = torch.Generator(device=self.embed.weight.device).manual_seed(seed)

        def tn(shape):
            t = torch.empty(shape, device=self.embed.weight.device)
            return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)

        D = self.c["hidden"]
        sconv_std = self.c.get("sconv_init_std", 0.02)
        dbeta_init = float(self.c.get("diag_beta_init", 0.35))
        z = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z / D)
        self.lm_head.weight.copy_(z / math.sqrt(D))

        self.embed_norm.fill_(1.0)
        self.norm.fill_(1.0)
        self.final_input_query.zero_()
        if self.message_queries is not None:
            self.message_queries.zero_()

        for blk in self.layers:
            for m in blk.modules():
                if isinstance(m, nn.Linear):
                    m.weight.copy_(tn(m.weight.shape) / math.sqrt(m.weight.shape[1]))
            if blk.attn_res_query is not None:
                blk.attn_res_query.zero_()
            blk.mlp_res_query.zero_()
            if blk.is_sliding:
                blk.input_layernorm.fill_(1.0)
                if not blk.use_holo:
                    blk.k_sconv.copy_(tn(blk.k_sconv.shape) * sconv_std)
                    blk.v_sconv.copy_(tn(blk.v_sconv.shape) * sconv_std)
            else:
                blk.q_input_layernorm.fill_(1.0)
                blk.k_input_layernorm.fill_(1.0)
                blk.v_input_layernorm.fill_(1.0)
                if not blk.use_holo:
                    blk.k_sconv_static.zero_()
                    blk.v_sconv_static.zero_()
            blk.post_attention_layernorm.fill_(1.0)
            blk.q_scale.fill_(1.0)
            if blk.use_holo:
                blk.k_scale.fill_(1.0)
                blk.diag_beta.fill_(dbeta_init)
                q_sz = blk.H // 4
                blk.holo_logit.zero_()
                blk.atom_q.zero_()
                blk.atom_k.zero_()
                for qi, gm in enumerate((0.35, 0.65, 0.82)):
                    sl = slice((qi + 1) * q_sz, (qi + 2) * q_sz)
                    blk.holo_logit[sl].fill_(math.log((gm / 0.90) / (1.0 - gm / 0.90)))
                    blk.atom_q[sl].fill_(0.25)
                    blk.atom_k[sl].fill_(0.25)
                blk.holo_scale_q.fill_(1.0)
                blk.holo_scale_k.fill_(1.0)
                if blk.ss_gain is not None:
                    blk.ss_gain.zero_()
                # LexSym initialization: align K upper-32 suffix rows with Q upper-32 suffix rows on Holo quarters 1..3
                wq_v = blk.q_proj.weight.view(blk.H, blk.hd, D)
                wk_v = blk.k_proj.weight.view(blk.KV, blk.hd, D)
                wk_v[q_sz:, 32:, :].copy_(wq_v[q_sz:, 32:, :])
            if blk.post_attn_sconv is not None:
                blk.post_attn_sconv.copy_(tn(blk.post_attn_sconv.shape) * sconv_std)
            if blk.post_mlp_sconv is not None:
                blk.post_mlp_sconv.copy_(tn(blk.post_mlp_sconv.shape) * sconv_std)

        if self.ve_embeds is not None:
            default_ve_std = 0.02 if self.use_holo else (0.25 / math.sqrt(D))
            default_ve_bias = 0.0 if self.use_holo else -2.2
            ve_std = float(self.c.get("ve_init_std", default_ve_std))
            ve_bias = float(self.c.get("ve_gate_bias_init", default_ve_bias))
            for ve_tab in self.ve_embeds:
                if ve_std > 0.0:
                    ve_tab.weight.copy_(tn(ve_tab.weight.shape) * ve_std)
                else:
                    ve_tab.weight.zero_()
            self.ve_gate_w.zero_()
            self.ve_gate_b.fill_(ve_bias)

    def embed_lookup(self, ids_1d: torch.Tensor) -> torch.Tensor:
        if self.use_surface:
            return lexical.embed(ids_1d, self.embed.weight, self.surface_rows)
        return self.embed(ids_1d)

    def ve_lookup(self, bank_idx: int, ids_1d: torch.Tensor) -> torch.Tensor:
        w = self.ve_embeds[bank_idx].weight
        if self.use_ve_surface:
            ve_kv = int(self.c.get("ve_heads", self.c["kv_heads"]))
            return lexical.embed_per_head(ids_1d, w, self.surface_rows, ve_kv, self.c["head_dim"])
        return F.embedding(ids_1d, w)

    def lm_head_weight(self) -> torch.Tensor:
        if self.use_head_surface:
            return lexical.compose_vocab(self.lm_head.weight, self.surface_rows)
        return self.lm_head.weight

    @torch.no_grad()
    def fold_surface_into_embed(self):
        if self.use_surface:
            folded = lexical.fold_weight(self.embed.weight.data, self.surface_rows)
            self.embed.weight.data.copy_(folded)
            self.use_surface = False
            self.c["use_surface"] = False
        if self.ve_embeds is not None and self.use_ve_surface:
            ve_kv, hd = int(self.c.get("ve_heads", self.c["kv_heads"])), int(self.c["head_dim"])
            for ve_tab in self.ve_embeds:
                folded_ve = lexical.fold_weight_per_head(ve_tab.weight.data, self.surface_rows, ve_kv, hd)
                ve_tab.weight.data.copy_(folded_ve)
            self.use_ve_surface = False
            self.c["use_ve_surface"] = False
        if self.use_head_surface:
            lexical.fold_surface_rows_(self.lm_head.weight.data, self.surface_rows)
            self.use_head_surface = False
            self.c["use_head_surface"] = False

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        ve_emb = sum(e.weight.numel() for e in self.ve_embeds) if self.ve_embeds is not None else 0
        head = self.lm_head.weight.numel()
        non_emb = total - emb - ve_emb - head
        loop_s, loop_e, n_passes = self.c["loop_start"], self.c["loop_end"], int(self.c["loop_num_passes"])
        loop_layer_params = sum(p.numel() for blk in self.layers[loop_s:loop_e] for p in blk.parameters())
        msg_gate_params = sum(
            p.numel()
            for blk in self.layers[loop_s:loop_e]
            if blk.is_loop_layer
            for g in (blk.q_msg_gate, blk.k_msg_gate, blk.v_msg_gate, blk.mlp_msg_gate)
            for p in g.parameters()
        )
        mq_numel = self.message_queries.numel() if self.message_queries is not None else 0
        logical_non_emb = (
            (non_emb - msg_gate_params - mq_numel)
            + max(0, n_passes - 1) * (loop_layer_params + mq_numel)
        )
        return dict(
            total_params=total,
            embed_params=emb,
            ve_embed_params=ve_emb,
            lm_head_params=head,
            embed_plus_head_params=emb + ve_emb + head,
            non_embed_params=non_emb,
            active_non_embed_params=non_emb,
            logical_non_embed_activations=logical_non_emb,
        )

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes: int | None = None):
        """ids [N] (flattened windows) -> final-normed hidden states [N, D] in bf16."""
        n_passes = int(self.c["loop_num_passes"]) if num_passes is None else int(num_passes)
        if self.message_queries is None:
            n_passes = 1
        eps = self.c["eps"]
        n_tok = ids.numel()
        if max_seqlen <= 0:
            max_seqlen = int((cu_seqlens[1:] - cu_seqlens[:-1]).max()) if cu_seqlens.numel() > 1 else n_tok
        doc_start, doc_end, doc_pos, log_scale, same1, same2, same3, doc_keep, log_pos = build_doc_meta(
            cu_seqlens, n_tok, self.c["log_scaling_n_floor"], self.c["log_scaling_alpha"]
        )
        theta_glob = float(self.c["rope_theta"])
        theta_loc = float(self.c.get("rope_theta_local", theta_glob))
        rope_cos_g, rope_sin_g = self._get_rope(max_seqlen, ids.device, theta_glob)
        pos_clamped = doc_pos.clamp(min=0, max=rope_cos_g.shape[0] - 1)
        cos_glob = rope_cos_g.index_select(0, pos_clamped)
        sin_glob = rope_sin_g.index_select(0, pos_clamped)
        if abs(theta_loc - theta_glob) > 1e-6:
            rope_cos_l, rope_sin_l = self._get_rope(max_seqlen, ids.device, theta_loc)
            cos_loc = rope_cos_l.index_select(0, pos_clamped)
            sin_loc = rope_sin_l.index_select(0, pos_clamped)
        else:
            cos_loc, sin_loc = cos_glob, sin_glob
        meta = (
            doc_start, doc_end, log_scale, same1, same2, same3, doc_keep, log_pos,
            cu_seqlens, int(max_seqlen), cos_loc, sin_loc, cos_glob, sin_glob,
        )

        act_dt = torch.bfloat16 if ids.is_cuda else torch.float32
        emb_x = self.embed_lookup(ids)
        if self.training and self.emb_drop_p > 0.0:
            emb_x = F.dropout(emb_x, p=self.emb_drop_p, training=True)
        hidden_states = rms_norm(emb_x, self.embed_norm, eps).to(act_dt)
        normed_blocks: list[torch.Tensor] = []

        loop_start, loop_end = self.c["loop_start"], self.c["loop_end"]
        num_loop = loop_end - loop_start
        n_p_cfg = int(self.c["loop_num_passes"])
        use_ckpt = torch.is_grad_enabled() and self.c.get("checkpoint_loop", False)

        if self.ve_embeds is not None:
            ve_banks = [
                self.ve_lookup(bi, ids).to(act_dt)
                for bi in range(len(self.ve_embeds))
            ]
            if self.training and self.emb_drop_p > 0.0:
                ve_banks = [F.dropout(vb, p=self.emb_drop_p, training=True) for vb in ve_banks]
            n_pre_ve = int(loop_start) if self.use_holo else max(0, loop_start - 1)
            coda_gate_off = n_pre_ve + n_p_cfg * num_loop
            is_cycle = (self.ve_mode == "cycle5")
            n_vb = len(ve_banks)
        else:
            ve_banks = None
            n_pre_ve = 0
            coda_gate_off = 0
            is_cycle = False
            n_vb = 0

        for pi, blk in enumerate(self.layers[:loop_start]):
            if ve_banks is not None and (self.use_holo or pi > 0):
                g_idx = pi if self.use_holo else (pi - 1)
                ve_cur = ve_banks[g_idx % n_vb] if is_cycle else ve_banks[0]
                gw_cur = self.ve_gate_w[g_idx]
                gb_cur = self.ve_gate_b[g_idx]
            else:
                ve_cur = gw_cur = gb_cur = None
            if use_ckpt:
                new_h, nbr = grad_ckpt(
                    blk, hidden_states, normed_blocks, None, meta, ve_cur, gw_cur, gb_cur,
                    use_reentrant=False, preserve_rng_state=False,
                )
            else:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta, ve_cur, gw_cur, gb_cur)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        pre_loop_hidden = hidden_states
        pre_loop_blocks = list(normed_blocks)
        num_pre_loop_blocks = len(pre_loop_blocks)

        for li, blk in enumerate(self.layers[loop_start:loop_end]):
            if ve_banks is not None:
                g_idx = n_pre_ve + li
                ve_cur = (
                    ve_banks[g_idx % n_vb]
                    if is_cycle
                    else ve_banks[0 if self.ve_mode == "single" else 1]
                )
                gw_cur = self.ve_gate_w[g_idx]
                gb_cur = self.ve_gate_b[g_idx]
            else:
                ve_cur = gw_cur = gb_cur = None
            if use_ckpt:
                new_h, nbr = grad_ckpt(
                    blk, hidden_states, normed_blocks, None, meta, ve_cur, gw_cur, gb_cur,
                    use_reentrant=False, preserve_rng_state=False,
                )
            else:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta, ve_cur, gw_cur, gb_cur)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        for p_idx in range(1, n_passes):
            prev_blocks = normed_blocks[num_pre_loop_blocks + 1:]
            prev_hidden = hidden_states
            hidden_states = pre_loop_hidden
            normed_blocks = list(pre_loop_blocks)
            all_msgs = message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps)
            p_clamped = min(p_idx, n_p_cfg - 1)
            for li, blk in enumerate(self.layers[loop_start:loop_end]):
                msgs_i = all_msgs[li].unbind(0)
                if ve_banks is not None:
                    g_idx = n_pre_ve + p_clamped * num_loop + li
                    if is_cycle:
                        ve_cur = ve_banks[g_idx % n_vb]
                    elif self.ve_mode == "pass":
                        ve_cur = ve_banks[1 + p_clamped]
                    elif self.ve_mode == "shared":
                        ve_cur = ve_banks[1]
                    else:
                        ve_cur = ve_banks[0]
                    gw_cur = self.ve_gate_w[g_idx]
                    gb_cur = self.ve_gate_b[g_idx]
                else:
                    ve_cur = gw_cur = gb_cur = None
                if use_ckpt:
                    new_h, nbr = grad_ckpt(
                        blk, hidden_states, normed_blocks, msgs_i, meta, ve_cur, gw_cur, gb_cur,
                        use_reentrant=False, preserve_rng_state=False,
                    )
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, msgs_i, meta, ve_cur, gw_cur, gb_cur)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

        coda_layers = self.layers[loop_end:]
        n_coda_ckpt = max(0, len(coda_layers) - 2)
        for ci, blk in enumerate(coda_layers):
            if ve_banks is not None:
                g_idx = coda_gate_off + ci
                ve_cur = ve_banks[g_idx % n_vb] if is_cycle else ve_banks[-1]
                gw_cur = self.ve_gate_w[g_idx]
                gb_cur = self.ve_gate_b[g_idx]
            else:
                ve_cur = gw_cur = gb_cur = None
            if use_ckpt and ci < n_coda_ckpt:
                new_h, nbr = grad_ckpt(
                    blk, hidden_states, normed_blocks, None, meta, ve_cur, gw_cur, gb_cur,
                    use_reentrant=False, preserve_rng_state=False,
                )
            else:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta, ve_cur, gw_cur, gb_cur)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        final_h = _BLOCK_AR(normed_blocks, hidden_states, self.final_input_query, eps)
        return rms_norm_f32(final_h, self.norm, eps).to(act_dt)


# --------------------------------------------------------------------------------------------- Spec 8.2 scorer wrapper
class _M:
    """Spec 8.2 model object (strictly causal, strictly stateless across calls/windows)."""

    def __init__(
        self,
        model: Inkling2Mini,
        tok,
        device: torch.device,
        context: int,
        num_passes: int | None = None,
        temperature: float = 1.0,
    ):
        self.model = model
        self.tok = tok
        self.device = device
        self.bos_id = None
        self.context = int(context)
        self.num_passes = num_passes
        self.inv_temp = 1.0 / max(1e-4, float(temperature))
        self.eos_id = int(model.c.get("eos_id", EOS_ID))
        self._is_copy_tok = isinstance(tok, CopyTikTok)
        self.logit_softcap = bool(model.c.get("logit_softcap", False))
        w_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
        self._score_wt = model.lm_head_weight().detach().to(device=device, dtype=w_dt).t().contiguous()
        self._has_out_dtype = bool(device.type == "cuda")

    def eval(self):
        self.model.eval()
        return self

    def tokenize(self, text: str):
        if self._is_copy_tok:
            return self.tok.encode(text)
        return self.tok.encode(text, add_special_tokens=False).ids

    def detokenize(self, ids):
        if self._is_copy_tok:
            return self.tok.decode(ids)
        return self.tok.decode([int(i) for i in ids], skip_special_tokens=False)

    def token_offsets(self, text: str):
        if self._is_copy_tok:
            return self.tok.token_offsets(text)
        return self.tok.encode(text, add_special_tokens=False).offsets

    @torch.no_grad()
    def logits(self, ids: torch.Tensor):
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context
        cu, mx = doc_boundaries(ids, eos_id=self.eos_id)
        h = self.model.hidden(ids.flatten(), cu, mx, num_passes=self.num_passes)
        Wt = self._score_wt
        V = Wt.shape[1]
        out = torch.empty((B * T, V), dtype=torch.float32, device=self.device)
        inv_t = self.inv_temp
        use_sc = self.logit_softcap
        use_bf16_mm = self._has_out_dtype and (h.dtype == torch.bfloat16)
        for i in range(0, B * T, 4096):
            hi = h[i:i + 4096]
            oi = out[i:i + 4096]
            if use_bf16_mm:
                torch.mm(hi, Wt, out=oi, out_dtype=torch.float32)
            else:
                torch.mm(hi.float(), Wt, out=oi)
            if use_sc:
                oi.add_(5.0).mul_(1.0 / 7.5).sigmoid_().mul_(23.0)
            if inv_t != 1.0:
                oi.mul_(inv_t)
        return out.view(B, T, V)


def load(out_dir: str, device="cuda", num_passes: int | None = None):
    dev = torch.device(device)
    with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    mcfg = dict(cfg["model"])
    mcfg["use_surface"] = False
    mcfg["use_ve_surface"] = False
    mcfg["use_head_surface"] = False
    with torch.device("meta"):
        model = Inkling2Mini(mcfg)
    sd = torch.load(os.path.join(out_dir, "model.pt"), map_location=dev, weights_only=True)
    model.load_state_dict(sd, strict=True, assign=True)
    model.surface_rows = torch.zeros(int(mcfg["vocab"]), 3, dtype=torch.long, device=dev)
    model.eval()

    custom_tok_path = os.path.join(out_dir, "custom_tokenizer.json")
    if os.path.isfile(custom_tok_path):
        tok = CopyTikTok.load(custom_tok_path)
    else:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(os.path.join(out_dir, "tokenizer.json"))

    eval_cfg = cfg.get("eval", {})
    eff_passes = int(eval_cfg.get("num_passes", mcfg["loop_num_passes"])) if num_passes is None else int(num_passes)
    temp = float(eval_cfg.get("temperature", 1.0))
    return _M(model, tok, dev, int(mcfg["seq_len"]), num_passes=eff_passes, temperature=temp)
