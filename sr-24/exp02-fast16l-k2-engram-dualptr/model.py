"""32K Context-Echoed Birkhoff-mHC + 3D Layout/VO-RoPE Copy-GAU + 4-Stage Causal Inference (`sr-24/exp01`).

Campaign: `speedrun` (`sr-24`).
Builds-on:
  - `sr-45/scaled-pointer-stack@336b80fc` (Copy-GAU + SessionPointer + RenderCopy)
  - `sr-52/layout-rope@d41efa32` / `sr-54/layout-rope@9dbd46a7` (Causal 3D LayoutRoPE)
  - Literature Digest 01 (`#e12c090`): Krause et al. (2017, 2019) Dynamic Evaluation; Sun et al. (2024) YOCO / Context-Echoed
    Shared KV; Su et al. (2024) RoFormer / Value-Output RoPE; Xie et al. (2025) / Zhu et al. (2025) Birkhoff Doubly-Stochastic
    Hyper-Connections (`mHC`); Merity et al. (2017) & Grave et al. (2017) Pointer-Sentinel Continuous Cache; Xiao et al. (2024)
    Attention Sinks.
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

import retrieval_heads as RH
import triton_kernels as TK

BOS_ID, EOS_ID = 128000, 128001

# True-Symmetry Homomorphic Copy-BPE (`PAT_TRUE_SYM`, `sr-08/exp02` `#31ed580`):
# 1. Collapses interior `[\r\n]+ *\p{N}{1,6}\t` (`cat -n` / `nl` line-number gutters) into single tokens
#    without swallowing Python/C/JS indentation spaces (`+7.51%` exact `n=10` SessionPointer matches).
# 2. Mirrors single/double-escaped runs and quote-lead tokens symmetrically (`3.3x` faster BPE fit).
ISO_HOMO_COPY_BPE_PAT = (
    r'[\r\n]+ *\p{N}{1,6}\t|'
    r'(?:\\\\[nrt])+|(?:\\[nrt])+|[\r\n]+|'
    r' ?(?:\\\\["\'\\])+[^\s\\\p{L}\p{N}"\']*| ?(?:\\["\'\\])+[^\s\\\p{L}\p{N}"\']*| ?["\']+[^\s\\\p{L}\p{N}"\']*|\\u[0-9a-fA-F]{4}|'
    r'(?:\'s|\'t|\'re|\'ve|\'m|\'ll|\'d)|'
    r'[^\r\n\t"\'\p{L}\p{N}\\]?\p{L}+|\p{N}{1,3}|'
    r' ?[^\s"\'\\\p{L}\p{N}]+|\\+|\t+| +|\s+'
)
HOMO_COPY_BPE_PAT = ISO_HOMO_COPY_BPE_PAT
COPY_BPE_PAT = ISO_HOMO_COPY_BPE_PAT

DEFAULT_TOKENIZER_PATHS = (
    "/data/tokenizer/tokenizer.json",
    "/task/tokenizer/tokenizer.json",
    "<root>/marin_store_big/nanotb_public/dev/tokenizer/tokenizer.json",
    "<root>/marin_store_big/nanotb/tokenizer/tokenizer.json",
    "<root>/marin_store_big/synth_analysis/<private>/tokenizer/tokenizer.json",
)

CONFIG = dict(
    vocab=32768,
    bos_id=32757,
    eos_id=32758,
    eot_id=-1,
    hidden=1024,
    layers=16,
    enc_layers=0,
    enc_kv_heads=0,
    ced_every=2,
    use_ced=False,
    use_mhc=False,
    mhc_streams=4,
    ffn_layers=tuple(range(16)),
    d_ff=3072,
    swiglu_limit=7.0,
    use_layout_rope=False,
    use_vo_rope=False,
    use_surf_emb=True,
    surf_dim=32,
    surf_seed=0,
    use_engram=False,
    engram_heads=4,
    engram_buckets=524288,
    engram_dim=256,
    resid_drop_p=0.0,
    heads=16,
    kv_heads=16,
    gate_groups=2,
    head_dim=64,
    rope_dim=32,
    ve_gate_dim=32,
    unet_skips=True,
    global_shift_nope=True,
    diag_beta_low=0.05,
    diag_beta_high=0.80,
    use_ctw_isocopy=True,
    use_holo=True,
    use_lexmix_v=True,
    use_ssmax=False,
    use_ptr_sink=False,
    use_recency=True,
    use_lexsym_init=True,
    s_iso_init=0.25,
    ctw0_diag_init=0.5,
    ctw0_bias_init=-2.0,
    holo_gammas=(0.35, 0.65, 0.82),
    atom_init=0.25,
    window_schedule=(1024, 2048, 8192, -1),
    dec_window_loc=1024,
    dec_window_swa=2048,
    window_pattern="SSSL",
    short_window=2048,
    rope_theta=1000000.0,
    eps=1e-5,
    seq_len=32768,
)

# Member A (~353M dense, 0% ZeRO-1 Muon pad): 16L x 1024D, d_ff=3072, windows=(1024,2048,8192,-1), surf_seed=0
CONFIG_MEMBER_A = dict(CONFIG)

# Member B (~890M = ~353M dense + ~537M 4-head Gutter-Coalesced LazyEngram): orthogonal windows=(512,1536,4096,-1), surf_seed=1337
CONFIG_MEMBER_B = dict(
    CONFIG,
    use_mhc=False,
    unet_skips=True,
    use_vo_rope=False,
    use_ced=False,
    window_schedule=(512, 1536, 4096, -1),
    window_pattern="SSSL",
    short_window=2048,
    ffn_layers=tuple(range(16)),
    d_ff=3072,
    use_surf_emb=True,
    surf_dim=32,
    surf_seed=1337,
    use_engram=True,
    engram_heads=4,
    engram_buckets=524288,
    engram_dim=256,
)

_FA3_CAPS = {}
_DUAL_CAPS = {}


class CopyTikTok:
    """Lossless byte-level BPE tokenizer backed by tiktoken with exact contiguous UTF-8 character offsets."""

    def __init__(
        self,
        pat_str: str,
        mergeable_ranks: dict,
        special_tokens: dict,
        vocab_size: int,
        bos_id: int,
        eos_id: int,
    ):
        import tiktoken

        self.pat_str = pat_str
        self.mergeable_ranks = mergeable_ranks
        self.special_tokens = dict(special_tokens)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        max_id = max(
            max(mergeable_ranks.values()) if mergeable_ranks else 0,
            max(special_tokens.values()) if special_tokens else 0,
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
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int32)
        char_len = [-1] * self.vocab_size
        for idx, b in enumerate(pb):
            try:
                char_len[idx] = len(b.decode("utf-8"))
            except UnicodeDecodeError:
                char_len[idx] = -1
        self.char_len = char_len

    def encode(self, text: str) -> list:
        return self._enc.encode(text, allowed_special="all")

    def encode_batch(self, texts: list, num_threads: int = 4) -> list:
        return self._enc.encode_batch(texts, num_threads=max(1, int(num_threads)), allowed_special="all")

    def decode(self, ids) -> str:
        pb = self.pb
        return b"".join(pb[int(i)] for i in ids).decode("utf-8", errors="replace")

    def token_to_id(self, s: str):
        if s in self.special_tokens:
            return self.special_tokens[s]
        b = s.encode("utf-8")
        return self.mergeable_ranks.get(b)

    def token_offsets(self, text: str) -> list:
        """Strictly contiguous `[0, len(text)]` character span tiling (`out[k][1] == out[k+1][0]`)."""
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
            for j in range(read, i):
                out[j] = (pos, pos)
            out[i] = (pos, end)
            pos = end
            buf = b""
            read = i + 1
        if read < n:
            end = len(text)
            for j in range(read, n - 1):
                out[j] = (pos, pos)
            out[n - 1] = (pos, end)
        return out

    def save(self, path: str):
        n_merge = (max(self.mergeable_ranks.values()) + 1) if self.mergeable_ranks else 0
        ordered = [None] * n_merge
        for b_seq, idx in self.mergeable_ranks.items():
            ordered[idx] = base64.b64encode(b_seq).decode("ascii")
        payload = {
            "type": "copy_tiktok",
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
            vocab_size=int(d["vocab_size"]),
            bos_id=int(d["bos_id"]),
            eos_id=int(d["eos_id"]),
        )


_RE_GUTTER_BYTES = re.compile(rb"^(?:[\r\n]+ *)?[0-9]{1,6}\t$")
_LAYOUT_ESC = re.compile(rb'\\+([nrt"\\])')
_LAYOUT_UNESC = {b"n": b"\n", b"r": b"\r", b"t": b"\t", b'"': b'"', b"\\": b"\\"}
_LAYOUT_GUTTER = re.compile(rb"(\n+) *[0-9]+\t$")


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


def build_rfc8259_conjugate_table(tok, vocab_size: int):
    phi_train, bij_lut, _, _ = build_transducer_conjugate_tables(tok, vocab_size)
    src_list = [i for i in range(vocab_size) if bij_lut[i] > i]
    dst_list = [int(bij_lut[i]) for i in src_list]
    return phi_train, src_list, dst_list


def build_surface_features(tok, vocab_size: int, surf_dim: int = 32, surf_seed: int = 0) -> np.ndarray:
    """Deterministic byte-level orthographic surface features `[V, surf_dim]` (`#72d6e9d`), folded to 0 ms at save."""
    feats = np.zeros((vocab_size, surf_dim), dtype=np.float32)
    pb = list(tok.pb[:vocab_size]) if hasattr(tok, "pb") else [b""] * vocab_size
    specials = set(tok.special_tokens.values()) if hasattr(tok, "special_tokens") else set()
    n_hash = max(0, surf_dim - 16)
    s_int = int(surf_seed)
    p1 = 131 + 2 * (s_int % 97)
    p2 = 137 + 2 * ((s_int // 97) % 89)
    salt = (s_int * 2654435761) & 0xFFFFFFFF
    for i in range(vocab_size):
        b = pb[i] if i < len(pb) else b""
        if i in specials:
            feats[i, 7] = 1.0
            if n_hash > 0:
                feats[i, 16 + ((i ^ salt) % n_hash)] = 1.0
            continue
        L = len(b)
        if L == 0:
            continue
        feats[i, 0] = math.log1p(L) * (1.0 / 3.0)
        feats[i, 1] = 1.0 if b[0] == 32 else 0.0
        feats[i, 2] = 1.0 if all(ch in (9, 32) for ch in b) else 0.0
        feats[i, 3] = 1.0 if (10 in b or 13 in b) else 0.0
        feats[i, 4] = 1.0 if (b"\\n" in b or b"\\t" in b or b"\\r" in b) else 0.0
        feats[i, 5] = 1.0 if (34 in b or 39 in b or 92 in b) else 0.0
        feats[i, 6] = 1.0 if _RE_GUTTER_BYTES.match(b) is not None else 0.0
        has_up = has_lo = has_dg = has_us = has_br = False
        n_ind = 0
        still_ind = True
        for ch in b:
            if still_ind and ch in (9, 32, 10, 13):
                if ch == 32:
                    n_ind += 1
                elif ch == 9:
                    n_ind += 4
            else:
                still_ind = False
            if 65 <= ch <= 90:
                has_up = True
            elif 97 <= ch <= 122:
                has_lo = True
            elif 48 <= ch <= 57:
                has_dg = True
            elif ch == 95:
                has_us = True
            elif ch in b"()[]{}:.,;=+-*/<>":
                has_br = True
        feats[i, 8] = 1.0 if has_up else 0.0
        feats[i, 9] = 1.0 if has_lo else 0.0
        feats[i, 10] = 1.0 if has_dg else 0.0
        feats[i, 11] = 1.0 if has_us else 0.0
        feats[i, 12] = 1.0 if has_br else 0.0
        feats[i, 13] = min(2.0, float(n_ind) * (1.0 / 16.0))
        feats[i, 14] = float(b[0]) * (1.0 / 128.0) - 1.0
        feats[i, 15] = float(b[-1]) * (1.0 / 128.0) - 1.0
        if n_hash > 0:
            for k in range(L):
                c0 = b[k]
                c1 = b[k + 1] if k + 1 < L else 257
                c2 = b[k + 2] if k + 2 < L else 259
                h = (((c0 * p1 + c1) * p2 + c2) ^ salt) % n_hash
                feats[i, 16 + h] += 1.0 if ((k + s_int) % 2 == 0) else -1.0
    norms = np.sqrt(np.mean(feats * feats, axis=1, keepdims=True) + 1e-6)
    return (feats / norms).astype(np.float32)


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


def rope_tables(T: int, rope_dim: int, theta: float, device):
    assert rope_dim % 2 == 0
    if rope_dim == 0:
        z = torch.empty((T, 0), dtype=torch.float32, device=device)
        return z, z
    inv_freq = 1.0 / (theta ** (torch.arange(0, rope_dim, 2, device=device, dtype=torch.float32) / rope_dim))
    freqs = torch.outer(torch.arange(T, device=device, dtype=torch.float32), inv_freq)
    emb = torch.cat([freqs, freqs], -1)
    return emb.cos().contiguous(), emb.sin().contiguous()


class LayoutRoPE:
    """Strictly causal 3D rotary coordinates `(token_pos, logical_line, byte_col)` unifying raw & JSON-escaped code."""

    def __init__(self, tok, device, eot: int, rope_dim: int, theta: float, use_layout: bool = True):
        self.device = device
        self.eot = int(eot)
        self.rope_dim = int(rope_dim)
        self.theta = float(theta)
        self.use_layout = bool(use_layout) and (self.rope_dim >= 8) and (self.rope_dim % 2 == 0)

        if self.use_layout and hasattr(tok, "pb"):
            rows = []
            for piece in tok.pb:
                b = _LAYOUT_ESC.sub(lambda m: _LAYOUT_UNESC[m[1]], piece).replace(b"\r\n", b"\n").replace(b"\r", b"\n")
                b = _LAYOUT_GUTTER.sub(rb"\1", b)
                b = b.replace(b"\t", b"    ")
                rows.append((len(b), b.count(b"\n"), len(b.rsplit(b"\n", 1)[-1])))
            self.lut = torch.tensor(rows, dtype=torch.int32, device=device)
            n = self.rope_dim // 2
            nt, nr = n // 2, n // 4
            nc = n - nt - nr
            self.sizes = (nt, nr, nc)
            self.inv = tuple(
                base ** (-torch.arange(cnt, dtype=torch.float32, device=device) / cnt)
                for cnt, base in zip(self.sizes, (self.theta, 2048.0, 256.0))
            )
        else:
            self.use_layout = False
            self.lut = None
            self.inv_1d = (
                1.0 / (self.theta ** (torch.arange(0, self.rope_dim, 2, device=device, dtype=torch.float32) / self.rope_dim))
                if self.rope_dim > 0
                else torch.empty(0, dtype=torch.float32, device=device)
            )

    def compute_rope(self, ids, pos_ids):
        pos_flat = pos_ids.reshape(-1)
        N = pos_flat.shape[0]
        if N == 0 or self.rope_dim == 0:
            z = torch.empty((N, self.rope_dim), dtype=torch.float32, device=self.device)
            return z, z
        if not self.use_layout:
            freqs = pos_flat[:, None].float() * self.inv_1d[None, :]
            emb = torch.cat([freqs, freqs], dim=-1)
            return emb.cos().contiguous(), emb.sin().contiguous()

        ids_flat = ids.reshape(-1)
        width, breaks, tail = self.lut.index_select(0, ids_flat).unbind(1)
        reset = ((ids_flat == self.eot) | (pos_flat == 0)) if self.eot >= 0 else (pos_flat == 0)
        byte = width.cumsum(0, dtype=torch.int32)
        line = breaks.cumsum(0, dtype=torch.int32)
        start_line = torch.cummax(torch.where(reset, line - breaks, 0), 0).values
        start_byte = torch.cummax(torch.where((breaks != 0) | reset, byte - tail, 0), 0).values
        rel_line = line - start_line
        rel_col = byte - start_byte
        phase = torch.cat(
            [c[:, None].float() * inv for c, inv in zip((pos_flat, rel_line, rel_col), self.inv)],
            dim=-1,
        )
        phase = torch.cat([phase, phase], dim=-1)
        return phase.cos().contiguous(), phase.sin().contiguous()

    def __call__(self, ids, pos_ids):
        return self.compute_rope(ids, pos_ids)


def extract_vo_rope_cs(cos: torch.Tensor, sin: torch.Tensor):
    """Slices 8 representative `(pos, line, col)` rotary frequencies (`[N, 8]`) for 3D-equivariant `VO-RoPE`."""
    if cos.shape[1] >= 16:
        cos_vo = torch.cat([cos[:, :4], cos[:, 8:10], cos[:, 12:14]], dim=-1).contiguous()
        sin_vo = torch.cat([sin[:, :4], sin[:, 8:10], sin[:, 12:14]], dim=-1).contiguous()
    else:
        cos_vo = cos[:, :8].contiguous()
        sin_vo = sin[:, :8].contiguous()
    return cos_vo, sin_vo


class _EnsureContigGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x

    @staticmethod
    def backward(ctx, dout):
        return dout if dout.is_contiguous() else dout.contiguous()


def get_fa3_caps(H: int = 16, KV: int = 16, hd: int = 64):
    key = (H, KV, hd)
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
        wl = int(window) if window > 0 else None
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
    def backward(ctx, grad_out):
        q, k, v, out, lse, cu_seqlens, rng_state = ctx.saved_tensors
        unused = torch.empty(0, device=q.device)
        dq, dk, dv = torch.ops.aten._flash_attention_backward(
            grad_out.contiguous(), q, k, v, out, lse,
            cu_seqlens, cu_seqlens, ctx.max_seqlen, ctx.max_seqlen,
            0.0, True, rng_state, unused,
            window_size_left=ctx.wl, window_size_right=ctx.wr,
        )
        return dq, dk, dv, None, None, None


def _sdpa_varlen_fallback(q, k, v, cu_seqlens, window: int):
    outs = []
    enable_gqa = q.shape[1] != k.shape[1]
    cu = cu_seqlens.tolist()
    for i in range(len(cu) - 1):
        a, b = cu[i], cu[i + 1]
        L = b - a
        if L == 0:
            continue
        qi = q[a:b].transpose(0, 1).unsqueeze(0).float()
        ki = k[a:b].transpose(0, 1).unsqueeze(0).float()
        vi = v[a:b].transpose(0, 1).unsqueeze(0).float()
        if window < 0 or window >= L:
            yi = F.scaled_dot_product_attention(qi, ki, vi, is_causal=True, enable_gqa=enable_gqa)
        else:
            idx = torch.arange(L, device=q.device)
            mask = (idx[None, :] <= idx[:, None]) & ((idx[:, None] - idx[None, :]) <= window)
            yi = F.scaled_dot_product_attention(qi, ki, vi, attn_mask=mask, enable_gqa=enable_gqa)
        outs.append(yi.squeeze(0).transpose(0, 1).to(q.dtype))
    return torch.cat(outs, dim=0) if outs else q.new_empty((0, q.shape[1], q.shape[2]))


def gau_varlen_attn(q, k, v, cu_seqlens, max_seqlen: int, window: int):
    if q.is_cuda:
        fa3, glob_ok, win_ok = get_fa3_caps(q.shape[1], k.shape[1], q.shape[2])
        if fa3 is not None:
            if window < 0 and glob_ok:
                o = fa3.flash_attn_varlen_func(
                    q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen,
                    causal=True,
                )
                return _EnsureContigGrad.apply(o[0] if isinstance(o, tuple) else o)
            if window > 0 and win_ok:
                o = fa3.flash_attn_varlen_func(
                    q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen,
                    causal=True, window_size=(window, 0),
                )
                return _EnsureContigGrad.apply(o[0] if isinstance(o, tuple) else o)
        return _FA2VarlenFallback.apply(q, k, v, cu_seqlens, max_seqlen, window)
    return _sdpa_varlen_fallback(q, k, v, cu_seqlens, window)


def _sdpa_dual1_sep_ref(q, k_loc, v_loc, k_enc, v_enc, attn_sink, cu_seqlens, window_loc: int):
    """Exact FP32 eager/CPU reference for Dual-Branch LSE fusion `(SWA_loc + Global KV_enc + attn_sink)`."""
    N, H, hd = q.shape
    if N == 0:
        return q.new_empty((0, H, hd))
    scale = 1.0 / math.sqrt(float(hd))
    gqa_loc = H // k_loc.shape[1]
    gqa_enc = H // k_enc.shape[1]
    cu = cu_seqlens.tolist()
    outs = []
    for s_idx in range(len(cu) - 1):
        a, b = cu[s_idx], cu[s_idx + 1]
        L = b - a
        if L == 0:
            continue
        qi = q[a:b].float().transpose(0, 1)  # [H, L, hd]
        kl = k_loc[a:b].float().repeat_interleave(gqa_loc, dim=1).transpose(0, 1) if gqa_loc > 1 else k_loc[a:b].float().transpose(0, 1)
        vl = v_loc[a:b].float().repeat_interleave(gqa_loc, dim=1).transpose(0, 1) if gqa_loc > 1 else v_loc[a:b].float().transpose(0, 1)
        ke = k_enc[a:b].float().repeat_interleave(gqa_enc, dim=1).transpose(0, 1) if gqa_enc > 1 else k_enc[a:b].float().transpose(0, 1)
        ve = v_enc[a:b].float().repeat_interleave(gqa_enc, dim=1).transpose(0, 1) if gqa_enc > 1 else v_enc[a:b].float().transpose(0, 1)

        idx = torch.arange(L, device=q.device)
        m_glob = idx[None, :] <= idx[:, None]
        m_loc = m_glob & ((idx[:, None] - idx[None, :]) <= window_loc) if (0 < window_loc < L) else m_glob

        sl = torch.bmm(qi, kl.transpose(1, 2)) * scale
        sl = sl.masked_fill(~m_loc[None, :, :], float("-inf"))
        se = torch.bmm(qi, ke.transpose(1, 2)) * scale
        se = se.masked_fill(~m_glob[None, :, :], float("-inf"))

        if attn_sink is not None:
            ss = attn_sink.float().view(H, 1, 1).expand(H, L, 1)
            scores = torch.cat([sl, se, ss], dim=-1)
            probs = torch.softmax(scores, dim=-1)
            pl = probs[:, :, :L]
            pe = probs[:, :, L : 2 * L]
        else:
            scores = torch.cat([sl, se], dim=-1)
            probs = torch.softmax(scores, dim=-1)
            pl = probs[:, :, :L]
            pe = probs[:, :, L:]
        yi = torch.bmm(pl, vl) + torch.bmm(pe, ve)
        outs.append(yi.transpose(0, 1).to(q.dtype))
    return torch.cat(outs, dim=0)


def _unpad_lse_to_hn(lse: torch.Tensor, H: int, N: int, cu_seqlens: torch.Tensor, max_seqlen: int):
    if lse.ndim == 2 and lse.shape == (H, N):
        return lse.float(), None
    if lse.ndim == 3 and lse.shape[1] == H:
        B_seq, _, M = lse.shape
        cu64 = cu_seqlens.to(torch.long)
        lens = cu64[1:] - cu64[:-1]
        seg_id = torch.repeat_interleave(torch.arange(B_seq, device=lse.device, dtype=torch.long), lens)
        pos_in_seg = torch.arange(N, device=lse.device, dtype=torch.long) - cu64[:-1].index_select(0, seg_id)
        flat_idx = seg_id * M + pos_in_seg
        unpad = lse.float().permute(1, 0, 2).reshape(H, B_seq * M).index_select(1, flat_idx)
        return unpad, flat_idx
    raise RuntimeError(f"Unexpected FlashAttention LSE shape: {tuple(lse.shape)} for H={H}, N={N}")


class _FA2Dual1SepFn(torch.autograd.Function):
    """Exact Dual-Branch FlashAttention LSE fusion (`SWA_loc + Global KV_enc + attn_sink`)."""

    @staticmethod
    def forward(ctx, q, k_loc, v_loc, k_enc, v_enc, attn_sink, cu_seqlens, max_seqlen: int, window_loc: int):
        N, H, _ = q.shape
        wl = int(window_loc) if window_loc > 0 else None
        wr = 0 if window_loc > 0 else None
        o1, lse1, rng1, _, _ = torch.ops.aten._flash_attention_forward(
            q, k_loc, v_loc, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen,
            0.0, True, False, window_size_left=wl, window_size_right=wr,
        )
        o2, lse2, rng2, _, _ = torch.ops.aten._flash_attention_forward(
            q, k_enc, v_enc, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen,
            0.0, True, False, window_size_left=None, window_size_right=None,
        )
        L1_f = lse1.float()
        L2_f = lse2.float()
        L_fused_raw = torch.logaddexp(L1_f, L2_f)
        if attn_sink is not None:
            s_view = attn_sink.float().view((H, 1) if L1_f.ndim == 2 else (1, H, 1))
            L_fused_raw = torch.logaddexp(L_fused_raw, s_view)
        L_fused = L_fused_raw.to(lse1.dtype).contiguous()

        L1_hn, _ = _unpad_lse_to_hn(lse1, H, N, cu_seqlens, max_seqlen)
        L2_hn, _ = _unpad_lse_to_hn(lse2, H, N, cu_seqlens, max_seqlen)
        Lf_hn = torch.logaddexp(L1_hn, L2_hn)
        if attn_sink is not None:
            Lf_hn = torch.logaddexp(Lf_hn, attn_sink.float().view(H, 1))
        w1 = torch.exp(L1_hn - Lf_hn).transpose(0, 1).unsqueeze(-1)
        w2 = torch.exp(L2_hn - Lf_hn).transpose(0, 1).unsqueeze(-1)
        o_fused = (w1 * o1.float() + w2 * o2.float()).to(q.dtype).contiguous()
        w3_nh = (
            torch.exp(attn_sink.float().view(1, H) - Lf_hn.transpose(0, 1))
            if attn_sink is not None
            else torch.empty(0, device=q.device)
        )

        ctx.save_for_backward(
            q, k_loc, v_loc, k_enc, v_enc, o_fused, L_fused, cu_seqlens, rng1, rng2, w3_nh
        )
        ctx.has_sink = attn_sink is not None
        ctx.sink_dtype = attn_sink.dtype if attn_sink is not None else torch.float32
        ctx.max_seqlen = max_seqlen
        ctx.wl = wl
        ctx.wr = wr
        return o_fused

    @staticmethod
    def backward(ctx, dout):
        q, k_loc, v_loc, k_enc, v_enc, o_fused, L_fused, cu_seqlens, rng1, rng2, w3_nh = ctx.saved_tensors
        dout_c = dout.contiguous()
        unused = torch.empty(0, device=q.device)
        dq1, dk_loc, dv_loc = torch.ops.aten._flash_attention_backward(
            dout_c, q, k_loc, v_loc, o_fused, L_fused,
            cu_seqlens, cu_seqlens, ctx.max_seqlen, ctx.max_seqlen,
            0.0, True, rng1, unused,
            window_size_left=ctx.wl, window_size_right=ctx.wr,
        )
        dq2, dk_enc, dv_enc = torch.ops.aten._flash_attention_backward(
            dout_c, q, k_enc, v_enc, o_fused, L_fused,
            cu_seqlens, cu_seqlens, ctx.max_seqlen, ctx.max_seqlen,
            0.0, True, rng2, unused,
            window_size_left=None, window_size_right=None,
        )
        dq = dq1 + dq2
        if ctx.has_sink:
            dot_do_o = (dout_c.float() * o_fused.float()).sum(dim=-1)  # [N, H]
            dsink = -(w3_nh * dot_do_o).sum(dim=0).to(ctx.sink_dtype)
        else:
            dsink = None
        return dq, dk_loc, dv_loc, dk_enc, dv_enc, dsink, None, None, None


def get_dual_attn_caps(H: int, KV_loc: int, KV_enc: int, hd: int):
    """Validates `_FA2Dual1SepFn` forward + backward numerical parity against `_sdpa_dual1_sep_ref` on CUDA."""
    key = (H, KV_loc, KV_enc, hd)
    if key in _DUAL_CAPS:
        return _DUAL_CAPS[key]
    if not torch.cuda.is_available():
        _DUAL_CAPS[key] = False
        return False
    try:
        dev = torch.device("cuda", torch.cuda.current_device())
        g = torch.Generator(device=dev).manual_seed(2026)
        N_t = 96
        cu = torch.tensor([0, 48, 96], device=dev, dtype=torch.int32)
        with torch.enable_grad():
            q0 = torch.randn((N_t, H, hd), generator=g, device=dev, dtype=torch.bfloat16, requires_grad=True)
            kl0 = torch.randn((N_t, KV_loc, hd), generator=g, device=dev, dtype=torch.bfloat16, requires_grad=True)
            vl0 = torch.randn((N_t, KV_loc, hd), generator=g, device=dev, dtype=torch.bfloat16, requires_grad=True)
            ke0 = torch.randn((N_t, KV_enc, hd), generator=g, device=dev, dtype=torch.bfloat16, requires_grad=True)
            ve0 = torch.randn((N_t, KV_enc, hd), generator=g, device=dev, dtype=torch.bfloat16, requires_grad=True)
            sk0 = torch.randn((H,), generator=g, device=dev, dtype=torch.float32, requires_grad=True)
            do = torch.randn((N_t, H, hd), generator=g, device=dev, dtype=torch.bfloat16)

            y_ref = _sdpa_dual1_sep_ref(q0, kl0, vl0, ke0, ve0, sk0, cu, 16)
            g_ref = torch.autograd.grad(y_ref, (q0, kl0, vl0, ke0, ve0, sk0), grad_outputs=do)

            y_fa = _FA2Dual1SepFn.apply(q0, kl0, vl0, ke0, ve0, sk0, cu, 48, 16)
            g_fa = torch.autograd.grad(y_fa, (q0, kl0, vl0, ke0, ve0, sk0), grad_outputs=do)

            fwd_err = float((y_fa.float() - y_ref.float()).abs().max().item())
            bwd_err = max(float((a.float() - b.float()).abs().max().item()) for a, b in zip(g_fa, g_ref))
            ok = (fwd_err < 3e-2) and (bwd_err < 5e-2)
        _DUAL_CAPS[key] = ok
    except Exception:
        _DUAL_CAPS[key] = False
    return _DUAL_CAPS[key]


def ced_dual_varlen_attn(q, k_loc, v_loc, k_enc, v_enc, attn_sink, cu_seqlens, max_seqlen: int, window_loc: int):
    if q.is_cuda and get_dual_attn_caps(q.shape[1], k_loc.shape[1], k_enc.shape[1], q.shape[2]):
        return _FA2Dual1SepFn.apply(
            q, k_loc, v_loc, k_enc, v_enc, attn_sink, cu_seqlens, max_seqlen, window_loc
        )
    return _sdpa_dual1_sep_ref(q, k_loc, v_loc, k_enc, v_enc, attn_sink, cu_seqlens, window_loc)


def rms_norm(x, w, eps: float):
    return TK.fused_rms_norm(x, w, eps)


def apply_partial_rope_f32(xf, cos, sin, r_dim: int):
    if r_dim <= 0:
        return xf
    xr, xs = xf[..., :r_dim], xf[..., r_dim:]
    d = r_dim // 2
    rot = torch.cat([-xr[..., d:], xr[..., :d]], -1)
    xr_out = xr * cos[:, None, :] + rot * sin[:, None, :]
    return torch.cat([xr_out, xs], -1)


def hc_mixes_fn(
    xs: torch.Tensor,
    norm_w: torch.Tensor,
    fn_w: torch.Tensor,
    base_b: torch.Tensor,
    scale_3: torch.Tensor,
    eps: float,
):
    """Birkhoff doubly-stochastic Manifold-Constrained Hyper-Connection (`mHC`) read & Sinkhorn stream mixer."""
    N, S, D = xs.shape
    dt = xs.dtype
    if N == 0:
        return (
            xs.new_empty((0, D)),
            xs.new_empty((0, S), dtype=torch.float32),
            xs.new_empty((0, S, S), dtype=torch.float32),
        )
    xn = TK.fused_rms_norm(xs.reshape(N, S * D), norm_w, eps)
    # `fn_w` is `[S * D, S * (S + 2)]` (`optim_zero1` base_1d)
    dyn = torch.matmul(xn.float(), fn_w.float()).view(N, S + 2, S)
    sc = scale_3.float()
    logits_pre = base_b[0:1, :].float() + sc[0] * dyn[:, 0:1, :]
    logits_post = base_b[1:2, :].float() + sc[1] * dyn[:, 1:2, :]
    log_M = base_b[2:, :].float() + sc[2] * dyn[:, 2:, :]
    for _ in range(4):
        log_M = log_M - torch.logsumexp(log_M, dim=-1, keepdim=True)
        log_M = log_M - torch.logsumexp(log_M, dim=-2, keepdim=True)
    M_res = torch.exp(log_M)
    h_pre = torch.softmax(logits_pre, dim=-1).squeeze(1)
    h_post = 2.0 * torch.sigmoid(logits_post).squeeze(1)
    x_in = torch.einsum("ns,nsd->nd", h_pre.to(dt), xs).contiguous()
    return x_in, h_post, M_res


def hc_apply_update(xs: torch.Tensor, y: torch.Tensor, h_post: torch.Tensor, M_res: torch.Tensor) -> torch.Tensor:
    dt = xs.dtype
    if xs.shape[0] == 0:
        return xs
    mixed = torch.einsum("nsj,njd->nsd", M_res.to(dt), xs)
    return (mixed + h_post.to(dt).unsqueeze(-1) * y.unsqueeze(1)).contiguous()


def _apply_holo_ref(
    qf: torch.Tensor,
    kf: torch.Tensor,
    ve_f: torch.Tensor,
    dk_flat: torch.Tensor,
    log_pos: torch.Tensor,
    ss_gain: torch.Tensor,
    holo_logit: torch.Tensor,
    holo_scale_q: torch.Tensor,
    holo_scale_k: torch.Tensor,
    atom_q: torch.Tensor,
    atom_k: torch.Tensor,
):
    N, H, _ = qf.shape
    if N == 0:
        return qf, kf
    q_sz = H // 4
    dk = dk_flat.reshape(N).bool()
    has_ss = (ss_gain is not None) and (log_pos is not None)
    lp = log_pos.reshape(N).float() if has_ss else None

    aq0 = atom_q[:q_sz].float().view(1, q_sz, 1)
    ak0 = atom_k[:q_sz].float().view(1, q_sz, 1)
    q0_hi = qf[:, :q_sz, 32:] + aq0 * ve_f[:, :q_sz, 32:]
    if has_ss:
        ss0 = 1.0 + lp.view(N, 1, 1) * ss_gain[:q_sz].float().view(1, q_sz, 1)
        q0_hi = q0_hi * ss0
    k0_hi = kf[:, :q_sz, 32:] + ak0 * ve_f[:, :q_sz, 32:]
    q_chunks = [torch.cat([qf[:, :q_sz, :32], q0_hi], dim=-1)]
    k_chunks = [torch.cat([kf[:, :q_sz, :32], k0_hi], dim=-1)]

    H_holo = H - q_sz
    th = (2.0 * torch.arange(16, dtype=torch.float32, device=qf.device) + 1.0) * (math.pi / 32.0)
    cr, ci = torch.cos(th).view(1, 16), torch.sin(th).view(1, 16)
    g = (0.90 * torch.sigmoid(holo_logit[q_sz:].float())).view(H_holo, 1)
    ar, ai = g * cr, g * ci

    aq_h = atom_q[q_sz:].float().view(1, H_holo, 1)
    ak_h = atom_k[q_sz:].float().view(1, H_holo, 1)
    xq = qf[:, q_sz:, 32:] + aq_h * ve_f[:, q_sz:, 32:]
    xk = kf[:, q_sz:, 32:] + ak_h * ve_f[:, q_sz:, 32:]

    xqr, xqi = xq[:, :, :16], xq[:, :, 16:]
    xkr, xki = xk[:, :, :16], xk[:, :, 16:]

    sqr = torch.zeros((H_holo, 16), dtype=torch.float32, device=qf.device)
    sqi = torch.zeros((H_holo, 16), dtype=torch.float32, device=qf.device)
    skr = torch.zeros((H_holo, 16), dtype=torch.float32, device=qf.device)
    ski = torch.zeros((H_holo, 16), dtype=torch.float32, device=qf.device)

    yq_list = []
    yk_list = []
    for t in range(N):
        if bool(dk[t].item()):
            nsqr = xqr[t] + (ar * sqr - ai * sqi)
            nsqi = xqi[t] + (ai * sqr + ar * sqi)
            nskr = xkr[t] + (ar * skr - ai * ski)
            nski = xki[t] + (ai * skr + ar * ski)
            sqr, sqi, skr, ski = nsqr, nsqi, nskr, nski
        else:
            sqr, sqi = xqr[t], xqi[t]
            skr, ski = xkr[t], xki[t]
        rsq = torch.rsqrt(((sqr * sqr).sum(dim=-1, keepdim=True) + (sqi * sqi).sum(dim=-1, keepdim=True)) * (1.0 / 32.0) + 1e-4)
        rsk = torch.rsqrt(((skr * skr).sum(dim=-1, keepdim=True) + (ski * ski).sum(dim=-1, keepdim=True)) * (1.0 / 32.0) + 1e-4)
        yq_list.append(torch.cat([sqr * rsq, sqi * rsq], dim=-1))
        yk_list.append(torch.cat([skr * rsk, ski * rsk], dim=-1))

    yq = torch.stack(yq_list, dim=0)
    yk = torch.stack(yk_list, dim=0)

    sq_sc = holo_scale_q[q_sz:].float().view(1, H_holo, 1)
    sk_sc = holo_scale_k[q_sz:].float().view(1, H_holo, 1)
    q_hi_out = yq * sq_sc
    if has_ss:
        ss_h = 1.0 + lp.view(N, 1, 1) * ss_gain[q_sz:].float().view(1, H_holo, 1)
        q_hi_out = q_hi_out * ss_h

    v1 = dk.clone()
    v1[0] = False
    yk_prev = torch.cat([torch.zeros_like(yk[:1]), yk[:-1]], dim=0)
    k_hi_out = torch.where(v1.view(N, 1, 1), yk_prev * sk_sc, torch.zeros_like(yk))

    q_chunks.append(torch.cat([qf[:, q_sz:, :32], q_hi_out], dim=-1))
    k_chunks.append(torch.cat([kf[:, q_sz:, :32], k_hi_out], dim=-1))
    return torch.cat(q_chunks, dim=1), torch.cat(k_chunks, dim=1)


def gau_pre_from_h(
    h, x0, wu, wv, wq, wk, wve, veg, qn, kn,
    ss_gain, rec_lin, rec_log, holo_logit, holo_scale_q, holo_scale_k, atom_q, atom_k, k_sink,
    cos, sin, doc_keep, log_pos, sink_mask,
    H: int, KV: int, hd: int, r_dim: int, veg_dim: int,
    do_shift: bool, use_holo: bool, use_lexmix_v: bool, eps: float,
):
    N = h.shape[0]
    dt = h.dtype
    u = F.silu(F.linear(h, wu.to(dt)))
    v_raw = F.linear(h, wv.to(dt))
    q_raw = F.linear(h, wq.to(dt))
    k_raw = F.linear(h, wk.to(dt))
    ve = F.linear(x0, wve.to(dt))

    sig = torch.sigmoid(F.linear(h[:, :veg_dim].float(), veg.view(KV, veg_dim)))
    g_ve = (2.0 * sig).to(dt).unsqueeze(-1)
    if use_lexmix_v:
        g_vr = (2.0 * (1.0 - sig)).to(dt).unsqueeze(-1)
        v = (g_vr * v_raw.view(N, KV, hd) + g_ve * ve.view(N, KV, hd)).contiguous()
    else:
        v = (v_raw.view(N, KV, hd) + g_ve * ve.view(N, KV, hd)).contiguous()

    qf = F.rms_norm(q_raw.view(N, H, hd).float(), (hd,), eps=eps) * qn.view(1, H, hd)
    kf = F.rms_norm(k_raw.view(N, KV, hd).float(), (hd,), eps=eps) * kn.view(1, KV, hd)

    has_holo = bool(use_holo and (holo_logit is not None) and r_dim == 32 and H == KV and H >= 4)
    if ss_gain is not None and log_pos is not None:
        ss_scale = 1.0 + log_pos.view(N, 1, 1) * ss_gain.view(1, H, 1).float()
        if has_holo:
            qf = torch.cat([qf[:, :, :32] * ss_scale, qf[:, :, 32:]], dim=-1)
        else:
            qf = qf * ss_scale
    qf = apply_partial_rope_f32(qf, cos, sin, r_dim)
    kf = apply_partial_rope_f32(kf, cos, sin, r_dim)

    has_rec = (rec_lin is not None) and (rec_log is not None) and (log_pos is not None) and (r_dim == 32) and (N > 0)
    if has_rec:
        lp_1d = log_pos.reshape(N).float()
        t_lin = (torch.exp(lp_1d) - 1.0) * (16.0 / 65536.0)
        t_log = lp_1d * (1.0 / 8.31801025)
        qf = qf.clone()
        kf = kf.clone()
        qf[:, :, 15] = 8.0 * rec_lin.float().view(1, H)
        qf[:, :, 31] = 8.0 * rec_log.float().view(1, H)
        kf[:, :, 15] = t_lin.view(N, 1)
        kf[:, :, 31] = t_log.view(N, 1)

    if has_holo:
        qf, kf = _apply_holo_ref(
            qf, kf, ve.view(N, KV, hd).float(), doc_keep.reshape(-1),
            log_pos, ss_gain, holo_logit, holo_scale_q, holo_scale_k, atom_q, atom_k,
        )
    elif do_shift and r_dim < hd and N > 1:
        k_hi = kf[:, :, r_dim:]
        k_prev = torch.cat([k_hi[:1], k_hi[:-1]], dim=0)
        k_sh = torch.where(doc_keep.view(N, 1, 1), k_prev, torch.zeros_like(k_hi))
        kf = torch.cat([kf[:, :, :r_dim], k_sh], dim=-1)

    q_out = qf.to(dt).contiguous()
    if k_sink is not None and sink_mask is not None and N > 0:
        sm = sink_mask.view(N, 1, 1)
        ks_f = k_sink.view(1, KV, hd).float().expand(N, KV, hd)
        if has_rec:
            ks_f = ks_f.clone()
            ks_f[:, :, 15] = ks_f[:, :, 15] + t_lin.view(N, 1)
            ks_f[:, :, 31] = ks_f[:, :, 31] + t_log.view(N, 1)
        k_out = torch.where(sm, ks_f.to(dt), kf.to(dt)).contiguous()
        v = torch.where(sm, torch.zeros_like(v), v).contiguous()
    else:
        k_out = kf.to(dt).contiguous()
    return u, v, q_out, k_out


def gau_post_single(
    u, av, v, diag_beta, wo, ln_post,
    KV: int, G_q: int, g_u: int, hd: int, eps: float,
    w_ctw0=None, b_ctw0=None, w_ctw1=None, b_ctw1=None, s_iso=None,
):
    N = u.shape[0]
    dt = u.dtype
    tot_g = G_q * g_u
    if w_ctw0 is not None and s_iso is not None and G_q == 1 and g_u == 2 and N > 0:
        av_f = av.float()
        v_f = v.float()
        e = 0.5 * torch.log((av_f * av_f).mean(dim=-1) + 1e-4)
        p0 = torch.sigmoid(F.linear(e, w_ctw0.view(KV, KV).float(), b_ctw0.float()))
        c0 = (p0 * s_iso.float().view(1, KV)).unsqueeze(-1)
        c1 = (2.0 * torch.sigmoid(F.linear(e, w_ctw1.view(KV, KV).float(), b_ctw1.float()))).unsqueeze(-1)
        db = diag_beta.view(1, KV, 2).to(dt).float()
        u_f = u.view(N, KV, 2, hd).float()
        g0 = ((u_f[:, :, 0, :] + c0) * (av_f + db[:, :, 0:1] * v_f)).to(dt)
        g1 = (u_f[:, :, 1, :] * (av_f + (c1 * db[:, :, 1:2]) * v_f)).to(dt)
        gated = torch.stack([g0, g1], dim=2).reshape(N, -1)
        o = F.linear(gated, wo.to(dt))
        return F.rms_norm(o.float(), (o.shape[-1],), weight=ln_post, eps=eps).to(dt)
    elif G_q == 1:
        av_eff = av.unsqueeze(2) + diag_beta.view(1, KV, g_u, 1).to(dt) * v.unsqueeze(2)
    else:
        av_e = av.view(N, KV, G_q, 1, hd).expand(N, KV, G_q, g_u, hd).reshape(N, KV, tot_g, hd)
        av_eff = av_e + diag_beta.view(1, KV, tot_g, 1).to(dt) * v.unsqueeze(2)
    o = F.linear(u * av_eff.reshape(N, -1), wo.to(dt))
    return F.rms_norm(o.float(), (o.shape[-1],), weight=ln_post, eps=eps).to(dt)


def compile_blocks(**kw):
    return


class MHGAUCEDLayer(nn.Module):
    """Copy-GAU block with optional Dual-Branch CED attention, 3D VO-RoPE, Birkhoff mHC, and Clamped-SwiGLU FFN."""

    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd = int(c["hidden"]), int(c["heads"]), int(c["kv_heads"]), int(c["head_dim"])
        L = int(c["layers"])
        L_enc = int(c.get("enc_layers", 4))
        KV_enc = int(c.get("enc_kv_heads", 4))
        use_ced = bool(c.get("use_ced", True)) and (0 < L_enc < L) and (KV_enc > 0)
        ced_every = max(1, int(c.get("ced_every", 2)))
        use_mhc = bool(c.get("use_mhc", True))
        S_mhc = int(c.get("mhc_streams", 4))
        ffn_set = {int(x) for x in c.get("ffn_layers", ())}
        has_ffn = layer_idx in ffn_set
        d_ff = int(c.get("d_ff", 1536))
        g_u = int(c.get("gate_groups", 2))
        r_dim = int(c.get("rope_dim", hd // 2))
        veg_dim = min(int(c.get("ve_gate_dim", 32)), D)
        assert H % KV == 0 and g_u >= 1 and r_dim % 2 == 0 and 0 <= r_dim <= hd

        EQ, EKV, EU = H * hd, KV * hd, H * g_u * hd
        self.layer_idx = layer_idx
        self.D, self.H, self.KV, self.G_q, self.g_u, self.hd = D, H, KV, H // KV, g_u, hd
        self.EQ, self.EKV, self.EU = EQ, EKV, EU
        self.r_dim, self.veg_dim, self.eps = r_dim, veg_dim, float(c["eps"])
        self.use_mhc = use_mhc
        self.S_mhc = S_mhc
        self.has_ffn = has_ffn
        self.d_ff = d_ff
        self.swiglu_limit = float(c.get("swiglu_limit", 7.0))
        self.use_vo_rope = bool(c.get("use_vo_rope", True)) and (hd == 64) and (r_dim >= 16)
        self.beta_low = float(c.get("diag_beta_low", 0.05))
        self.beta_high = float(c.get("diag_beta_high", 0.80))

        # Window & Dual-Branch CED assignment
        self.is_ced_dual = False
        if use_ced:
            if layer_idx < L_enc:
                sched = c.get("window_schedule", (512, 1024, 2048, -1))
                w_raw = int(sched[layer_idx % len(sched)])
                self.window = -1 if (w_raw < 0 or layer_idx == L_enc - 1) else w_raw
            elif layer_idx == L - 1:
                self.window = -1
            else:
                dec_rel = layer_idx - L_enc
                if (dec_rel % ced_every) == (ced_every - 1):
                    self.is_ced_dual = True
                    self.window = int(c.get("dec_window_loc", 1024))
                else:
                    self.window = int(c.get("dec_window_swa", 2048))
        else:
            sched = c.get("window_schedule")
            if sched:
                w_raw = int(sched[layer_idx % len(sched)])
                self.window = -1 if (w_raw < 0 or layer_idx == L - 1) else w_raw
            else:
                pat = str(c.get("window_pattern", "SSSL")).upper()
                is_long = (pat[layer_idx % len(pat)] == "L") or (layer_idx == L - 1)
                self.window = -1 if is_long else int(c.get("short_window", 2048))

        has_global_path = (self.window < 0) or self.is_ced_dual
        self.do_shift = bool(c.get("global_shift_nope", True)) and (self.window < 0)
        self.use_skip = (not use_mhc) and bool(c.get("unet_skips", True)) and (layer_idx >= L // 2)
        self.use_holo = (
            bool(c.get("use_holo", False))
            and (layer_idx >= 1 and (has_global_path or self.window >= 1024))
            and (r_dim == 32)
            and (H == KV)
            and (H >= 4)
        )
        self.use_lexmix_v = bool(c.get("use_lexmix_v", False))
        self.use_ssmax = bool(c.get("use_ssmax", False)) and has_global_path
        self.use_recency = bool(c.get("use_recency", False)) and (r_dim == 32)
        self.use_lexsym_init = bool(c.get("use_lexsym_init", False))
        self.use_ptr_sink = bool(c.get("use_ptr_sink", False))
        self.use_ctw = bool(c.get("use_ctw_isocopy", False)) and (g_u == 2) and (H == KV)
        self.holo_gammas = tuple(float(x) for x in c.get("holo_gammas", (0.35, 0.65, 0.82)))
        self.atom_init = float(c.get("atom_init", 0.25))
        self.s_iso_init = float(c.get("s_iso_init", 0.25))
        self.ctw0_diag_init = float(c.get("ctw0_diag_init", 0.5))
        self.ctw0_bias_init = float(c.get("ctw0_bias_init", -2.0))

        self.w_u = nn.Linear(D, EU, bias=False)
        self.w_v = nn.Linear(D, EKV, bias=False)
        self.w_q = nn.Linear(D, EQ, bias=False)
        self.w_k = nn.Linear(D, EKV, bias=False)
        self.w_o = nn.Linear(EU, D, bias=False)
        self.w_ve = nn.Linear(D, EKV, bias=False)

        if has_ffn:
            self.w_gate = nn.Linear(D, d_ff, bias=False)
            self.w_up = nn.Linear(D, d_ff, bias=False)
            self.w_down = nn.Linear(d_ff, D, bias=False)
            self.ffn_layernorm = nn.Parameter(torch.ones(D))
        else:
            self.w_gate = None
            self.w_up = None
            self.w_down = None
            self.register_parameter("ffn_layernorm", None)

        if use_mhc:
            self.register_parameter("resid_scale", None)
            self.register_parameter("x0_scale", None)
            self.register_parameter("skip_scale", None)
            self.hc_attn_norm = nn.Parameter(torch.ones(S_mhc * D))
            self.hc_attn_fn = nn.Parameter(torch.zeros(S_mhc * D, S_mhc * (S_mhc + 2)))
            self.hc_attn_base = nn.Parameter(self._make_hc_base_init(layer_idx * 2))
            self.hc_attn_scale = nn.Parameter(torch.full((3,), 0.10))
            if has_ffn:
                self.hc_ffn_norm = nn.Parameter(torch.ones(S_mhc * D))
                self.hc_ffn_fn = nn.Parameter(torch.zeros(S_mhc * D, S_mhc * (S_mhc + 2)))
                self.hc_ffn_base = nn.Parameter(self._make_hc_base_init(layer_idx * 2 + 1))
                self.hc_ffn_scale = nn.Parameter(torch.full((3,), 0.10))
            else:
                self.register_parameter("hc_ffn_norm", None)
                self.register_parameter("hc_ffn_fn", None)
                self.register_parameter("hc_ffn_base", None)
                self.register_parameter("hc_ffn_scale", None)
        else:
            self.resid_scale = nn.Parameter(torch.full((1,), 1.1))
            self.x0_scale = nn.Parameter(torch.full((1,), 0.1))
            if self.use_skip:
                self.skip_scale = nn.Parameter(torch.full((1,), 1.0))
            else:
                self.register_parameter("skip_scale", None)
            for nm in (
                "hc_attn_norm", "hc_attn_fn", "hc_attn_base", "hc_attn_scale",
                "hc_ffn_norm", "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale",
            ):
                self.register_parameter(nm, None)

        if self.is_ced_dual:
            self.attn_sink = nn.Parameter(torch.full((H,), -2.0))
        else:
            self.register_parameter("attn_sink", None)

        self.ve_gate = nn.Parameter(torch.zeros(KV * veg_dim))
        self.diag_beta = nn.Parameter(self._make_beta_init())
        self.q_norm = nn.Parameter(torch.ones(EQ))
        self.k_norm = nn.Parameter(torch.ones(EKV))
        if self.use_ssmax:
            self.ss_gain = nn.Parameter(torch.zeros(H))
        else:
            self.register_parameter("ss_gain", None)
        if self.use_recency:
            self.rec_lin = nn.Parameter(torch.zeros(H))
            self.rec_log = nn.Parameter(torch.zeros(H))
        else:
            self.register_parameter("rec_lin", None)
            self.register_parameter("rec_log", None)
        if self.use_holo:
            self.holo_logit = nn.Parameter(self._make_holo_logit_init())
            self.holo_scale_q = nn.Parameter(torch.ones(H))
            self.holo_scale_k = nn.Parameter(torch.ones(H))
            self.atom_q = nn.Parameter(self._make_atom_init())
            self.atom_k = nn.Parameter(self._make_atom_init())
        else:
            self.register_parameter("holo_logit", None)
            self.register_parameter("holo_scale_q", None)
            self.register_parameter("holo_scale_k", None)
            self.register_parameter("atom_q", None)
            self.register_parameter("atom_k", None)
        if self.use_ptr_sink:
            self.k_sink = nn.Parameter(torch.zeros(EKV))
        else:
            self.register_parameter("k_sink", None)
        if self.use_ctw:
            self.w_ctw0 = nn.Parameter((torch.eye(H) * self.ctw0_diag_init).reshape(-1))
            self.b_ctw0 = nn.Parameter(torch.full((H,), self.ctw0_bias_init))
            self.w_ctw1 = nn.Parameter(torch.zeros(H * H))
            self.b_ctw1 = nn.Parameter(torch.zeros(H))
            self.s_iso = nn.Parameter(torch.full((H,), self.s_iso_init))
        else:
            self.register_parameter("w_ctw0", None)
            self.register_parameter("b_ctw0", None)
            self.register_parameter("w_ctw1", None)
            self.register_parameter("b_ctw1", None)
            self.register_parameter("s_iso", None)
        self.input_layernorm = nn.Parameter(torch.ones(D))
        self.post_gau_layernorm = nn.Parameter(torch.ones(D))

    def _make_hc_base_init(self, site_idx: int) -> torch.Tensor:
        S = self.S_mhc
        b = torch.zeros((S + 2, S), dtype=torch.float32)
        # Mild staggered read/write stream preference (`mean(h_post) == 1.0`) breaking stream symmetry at step 0
        target = site_idx % S
        for s in range(S):
            b[0, s] = 0.35 if s == target else -0.1166667
            b[1, s] = 0.4054651 if s == target else -0.1335314  # 2*sigmoid -> ~1.20 on target, ~0.933 on others
        # Near-identity doubly-stochastic Birkhoff matrix (`diag=2.6`)
        b[2:, :] = torch.eye(S, dtype=torch.float32) * 2.6
        return b

    def _make_beta_init(self) -> torch.Tensor:
        if self.g_u == 1:
            return torch.full((self.H,), 0.5 * (self.beta_low + self.beta_high), dtype=torch.float32)
        ramp = torch.linspace(self.beta_low, self.beta_high, steps=self.g_u, dtype=torch.float32)
        return ramp.repeat(self.H)

    def _make_holo_logit_init(self) -> torch.Tensor:
        t = torch.zeros(self.H, dtype=torch.float32)
        q_sz = self.H // 4
        for q_idx, g_val in enumerate(self.holo_gammas[:3], start=1):
            p = min(max(g_val / 0.90, 1e-4), 1.0 - 1e-4)
            t[q_idx * q_sz : (q_idx + 1) * q_sz] = math.log(p / (1.0 - p))
        return t

    def _make_atom_init(self) -> torch.Tensor:
        t = torch.zeros(self.H, dtype=torch.float32)
        t[self.H // 4 :] = self.atom_init
        return t


class MHGAUCED(nn.Module):
    """32K Context-Echoed Birkhoff-mHC + 3D Layout/VO-RoPE + Sparse Clamped-SwiGLU Copy-GAU."""

    def __init__(self, c: dict):
        super().__init__()
        self.c = dict(c)
        V, D = int(c["vocab"]), int(c["hidden"])
        L = int(c["layers"])
        L_enc = int(c.get("enc_layers", 4))
        KV_enc = int(c.get("enc_kv_heads", 4))
        hd = int(c.get("head_dim", 64))
        self.L_enc = L_enc
        self.KV_enc = KV_enc
        self.hd = hd
        self.EKV_enc = KV_enc * hd
        self.use_mhc = bool(c.get("use_mhc", True))
        self.S_mhc = int(c.get("mhc_streams", 4))
        self.use_vo_rope = bool(c.get("use_vo_rope", True)) and (hd == 64) and (int(c.get("rope_dim", 32)) >= 16)
        self.drop_p = float(c.get("resid_drop_p", 0.0))

        self.embed = nn.Embedding(V, D)
        self.use_surf_emb = bool(c.get("use_surf_emb", False))
        self.surf_dim = int(c.get("surf_dim", 32))
        if self.use_surf_emb:
            self.surf_proj = nn.Parameter(torch.empty((self.surf_dim, D), dtype=torch.float32))
            self.surf_w = nn.Parameter(torch.full((1,), 0.12, dtype=torch.float32))
        else:
            self.register_parameter("surf_proj", None)
            self.register_parameter("surf_w", None)
        self.register_buffer("surf_feats", torch.zeros((V, self.surf_dim), dtype=torch.float32), persistent=False)

        self.use_engram = bool(c.get("use_engram", False))
        self.engram_heads = int(c.get("engram_heads", 4))
        self.engram_buckets = int(c.get("engram_buckets", 524288))
        self.engram_dim = int(c.get("engram_dim", 256))
        self._engram_gather_fn = None
        if self.use_engram:
            assert (self.engram_buckets & (self.engram_buckets - 1)) == 0, "engram_buckets must be power of 2"
            m_eng = self.engram_heads * self.engram_buckets
            d_eng = self.engram_heads * self.engram_dim
            self.register_buffer("engram_table", torch.zeros((m_eng, self.engram_dim), dtype=torch.bfloat16), persistent=True)
            self.engram_norm = nn.Parameter(torch.ones(d_eng))
            self.engram_gate = nn.Parameter(torch.full((D,), 0.08))
            self.w_eng = nn.Linear(d_eng, D, bias=False)
            self.register_buffer("eng_canon", torch.arange(V, dtype=torch.long), persistent=False)
            self.register_buffer("eng_is_gutter", torch.zeros(V, dtype=torch.bool), persistent=False)
            self.register_buffer("eng_indent_slot", torch.full((V,), -1, dtype=torch.long), persistent=False)
            self.register_buffer("eng_coal_raw", torch.zeros(1, dtype=torch.long), persistent=False)
        else:
            self.register_buffer("engram_table", None, persistent=False)
            self.register_parameter("engram_norm", None)
            self.register_parameter("engram_gate", None)
            self.w_eng = None

        self.emb_norm = nn.Parameter(torch.ones(D))
        self.layers = nn.ModuleList([MHGAUCEDLayer(c, i) for i in range(L)])
        self.use_ced = bool(c.get("use_ced", True)) and (0 < L_enc < L) and (KV_enc > 0) and any(
            blk.is_ced_dual for blk in self.layers
        )
        if self.use_ced:
            self.enc_kv_norm = nn.Parameter(torch.ones(D))
            self.w_k_enc = nn.Linear(D, self.EKV_enc, bias=False)
            self.w_v_enc = nn.Linear(D, self.EKV_enc, bias=False)
            self.k_enc_norm = nn.Parameter(torch.ones(hd))
            self.enc_k_sink = nn.Parameter(torch.zeros(self.EKV_enc))
            self.enc_rec_lin = nn.Parameter(torch.zeros(KV_enc))
            self.enc_rec_log = nn.Parameter(torch.zeros(KV_enc))
            self.register_parameter("enc_ss_gain", None)
        else:
            self.register_parameter("enc_kv_norm", None)
            self.w_k_enc = None
            self.w_v_enc = None
            self.register_parameter("k_enc_norm", None)
            self.register_parameter("enc_k_sink", None)
            self.register_parameter("enc_rec_lin", None)
            self.register_parameter("enc_rec_log", None)
            self.register_parameter("enc_ss_gain", None)

        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, V, bias=False)
        self._packed_ws = None
        self._ws_dirty = True
        self._compile_disabled = False
        self.reset_parameters()

    def mark_weights_dirty(self):
        self._ws_dirty = True

    def disable_compile(self):
        self._compile_disabled = True

    def set_drop_p(self, p: float):
        self.drop_p = max(0.0, float(p))

    def set_engram_gather_fn(self, fn):
        self._engram_gather_fn = fn

    @torch.no_grad()
    def set_vocab_tables(self, tok, canon_lut=None):
        V = int(self.c["vocab"])
        dev = self.embed.weight.device
        if self.use_surf_emb:
            sf_np = build_surface_features(tok, V, self.surf_dim, surf_seed=int(self.c.get("surf_seed", 0)))
            self.surf_feats.copy_(torch.from_numpy(sf_np).to(device=dev, dtype=torch.float32))
        if self.use_engram and isinstance(tok, CopyTikTok):
            if canon_lut is None:
                _, _, canon_lut, _ = build_transducer_conjugate_tables(tok, V)
            keys_t, _, coal_meta = RH.build_pointer_tables(tok, canon_lut)
            self.eng_canon = keys_t.to(device=dev, dtype=torch.long)
            self.eng_is_gutter = coal_meta["is_gutter"].to(device=dev, dtype=torch.bool)
            self.eng_indent_slot = coal_meta["indent_slot"].to(device=dev, dtype=torch.long)
            self.eng_coal_raw = coal_meta["coal_raw"].to(device=dev, dtype=torch.long)

    @torch.no_grad()
    def fold_surface_rows(self):
        """Folds `surf_w * (surf_feats @ surf_proj)` into `embed.weight` so inference pays 0.00 ms overhead."""
        if not self.use_surf_emb or self.surf_proj is None or self.surf_w is None:
            return
        delta = self.surf_w.float() * (self.surf_feats.float() @ self.surf_proj.float())
        self.embed.weight.data.add_(delta.to(dtype=self.embed.weight.dtype))
        self.use_surf_emb = False
        self.c["use_surf_emb"] = False
        self.register_parameter("surf_proj", None)
        self.register_parameter("surf_w", None)

    def _compute_engram_indices(self, ids_flat: torch.Tensor, dk_flat: torch.Tensor) -> torch.Tensor:
        """Strictly causal 4-head Gutter-Coalesced canonical n-gram hashes (`orders = 2, 3, 4, 6`, `[N, H_eng]`)."""
        N = int(ids_flat.numel())
        dev = ids_flat.device
        if N == 0:
            return torch.empty((0, self.engram_heads), dtype=torch.long, device=dev)
        prev_id = F.pad(ids_flat[:-1], (1, 0), value=0)
        ind_sl = self.eng_indent_slot.index_select(0, ids_flat)
        is_coal = dk_flat & self.eng_is_gutter.index_select(0, prev_id) & (ind_sl >= 0)
        dk_prev = F.pad(dk_flat[:-1], (1, 0), value=False)
        idx_n = torch.arange(N, device=dev, dtype=torch.long)
        p1 = torch.where(is_coal, idx_n - 2, idx_n - 1).clamp(min=0)
        v1 = torch.where(is_coal, dk_flat & dk_prev, dk_flat)

        ind_safe = ind_sl.clamp(min=0)
        c_raw = torch.where(is_coal, self.eng_coal_raw.index_select(0, ind_safe), self.eng_canon.index_select(0, ids_flat))
        c0 = self.eng_canon.index_select(0, c_raw.clamp(0, self.eng_canon.numel() - 1)) + 1

        z0 = torch.zeros_like(c0)
        c1 = torch.where(v1, c0.index_select(0, p1), z0)
        v2 = v1 & v1.index_select(0, p1)
        p2 = p1.index_select(0, p1)
        c2 = torch.where(v2, c0.index_select(0, p2), z0)
        v3 = v2 & v1.index_select(0, p2)
        p3 = p1.index_select(0, p2)
        c3 = torch.where(v3, c0.index_select(0, p3), z0)
        v4 = v3 & v1.index_select(0, p3)
        p4 = p1.index_select(0, p3)
        c4 = torch.where(v4, c0.index_select(0, p4), z0)
        v5 = v4 & v1.index_select(0, p4)
        p5 = p1.index_select(0, p4)
        c5 = torch.where(v5, c0.index_select(0, p5), z0)

        B = self.engram_buckets
        mask = B - 1
        h0 = (c0 * 1315423911 + c1 * 2654435761) & mask
        h1 = (h0 * 2246822519 + c2 * 3266489917) & mask
        h2 = (h1 * 3266489917 + c3 * 668265263) & mask
        h3 = (h2 * 374761393 + c4 * 2654435761 + c5 * 1597334677) & mask
        cols = [h0, B + h1, 2 * B + h2, 3 * B + h3][: self.engram_heads]
        return torch.stack(cols, dim=-1)

    def _refresh_packed_bf16(self):
        with torch.no_grad():
            D = int(self.c["hidden"])
            L = len(self.layers)
            EKV = self.layers[0].EKV
            EU = self.layers[0].EU
            EQ = self.layers[0].EQ
            dev = self.embed.weight.device
            if self._packed_ws is None:
                self._packed_ws = {
                    "w_ve_all": torch.empty((L * EKV, D), dtype=torch.bfloat16, device=dev),
                    "w_ve_params": tuple(blk.w_ve.weight for blk in self.layers),
                    "w_uvqk": [torch.empty((EU + EKV + EQ + EKV, D), dtype=torch.bfloat16, device=dev) for _ in range(L)],
                    "w_o": [torch.empty((D, EU), dtype=torch.bfloat16, device=dev) for _ in range(L)],
                    "w_gu": [
                        torch.empty((2 * blk.d_ff, D), dtype=torch.bfloat16, device=dev) if blk.has_ffn else None
                        for blk in self.layers
                    ],
                    "w_down": [
                        torch.empty((D, blk.d_ff), dtype=torch.bfloat16, device=dev) if blk.has_ffn else None
                        for blk in self.layers
                    ],
                }
            ws = self._packed_ws
            w_ve_all = ws["w_ve_all"]
            for i, blk in enumerate(self.layers):
                w_ve_all[i * EKV : (i + 1) * EKV].copy_(blk.w_ve.weight)
                w_uvqk = ws["w_uvqk"][i]
                w_uvqk[:EU].copy_(blk.w_u.weight)
                w_uvqk[EU : EU + EKV].copy_(blk.w_v.weight)
                w_uvqk[EU + EKV : EU + EKV + EQ].copy_(blk.w_q.weight)
                w_uvqk[EU + EKV + EQ :].copy_(blk.w_k.weight)
                ws["w_o"][i].copy_(blk.w_o.weight)
                if blk.has_ffn:
                    ws["w_gu"][i][: blk.d_ff].copy_(blk.w_gate.weight)
                    ws["w_gu"][i][blk.d_ff :].copy_(blk.w_up.weight)
                    ws["w_down"][i].copy_(blk.w_down.weight)
            self._ws_dirty = False
            return ws

    @torch.no_grad()
    def reset_parameters(self, seed: int = 1337):
        g = torch.Generator(device="cpu").manual_seed(seed)
        D = int(self.c["hidden"])

        def tn(shape):
            t = torch.empty(shape, dtype=torch.float32)
            nn.init.trunc_normal_(t, std=1.0, a=-2.0, b=2.0, generator=g)
            return t.to(self.embed.weight.device)

        z = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z / D)
        self.lm_head.weight.copy_(z / math.sqrt(D))
        self.emb_norm.fill_(1.0)
        self.norm.fill_(1.0)
        if self.use_surf_emb and self.surf_proj is not None:
            self.surf_proj.copy_(tn(self.surf_proj.shape) / math.sqrt(float(max(1, self.surf_dim) * D)))
            self.surf_w.fill_(0.12)
        if self.use_engram and self.engram_table is not None:
            # Chunked CPU->GPU init so 537M rows never spike host/GPU FP32 temp RAM
            m_tot = self.engram_table.shape[0]
            step_m = 262144
            for s0 in range(0, m_tot, step_m):
                s1 = min(s0 + step_m, m_tot)
                t_chunk = torch.empty((s1 - s0, self.engram_dim), dtype=torch.float32)
                nn.init.trunc_normal_(t_chunk, std=0.02, a=-0.04, b=0.04, generator=g)
                self.engram_table[s0:s1].copy_(t_chunk.to(dtype=torch.bfloat16, device=self.engram_table.device))
            self.engram_norm.fill_(1.0)
            self.engram_gate.fill_(0.08)
            self.w_eng.weight.copy_(tn(self.w_eng.weight.shape) * (0.5 / math.sqrt(float(self.w_eng.weight.shape[1]))))

        if self.use_ced:
            self.enc_kv_norm.fill_(1.0)
            self.w_k_enc.weight.copy_(tn(self.w_k_enc.weight.shape) / math.sqrt(D))
            self.w_v_enc.weight.copy_(tn(self.w_v_enc.weight.shape) / math.sqrt(D))
            self.k_enc_norm.fill_(1.0)
            self.enc_k_sink.zero_()
            self.enc_rec_lin.zero_()
            self.enc_rec_log.zero_()

        for idx, blk in enumerate(self.layers):
            for lin in (blk.w_u, blk.w_v, blk.w_q, blk.w_k, blk.w_o, blk.w_ve):
                lin.weight.copy_(tn(lin.weight.shape) / math.sqrt(lin.weight.shape[1]))
            if blk.has_ffn:
                blk.w_gate.weight.copy_(tn(blk.w_gate.weight.shape) / math.sqrt(D))
                blk.w_up.weight.copy_(tn(blk.w_up.weight.shape) / math.sqrt(D))
                blk.w_down.weight.copy_(tn(blk.w_down.weight.shape) / (math.sqrt(2.0 * len(self.layers) * blk.d_ff)))
                blk.ffn_layernorm.fill_(1.0)
            if blk.use_mhc:
                sd_fn = 0.02 / math.sqrt(float(blk.S_mhc * D))
                blk.hc_attn_norm.fill_(1.0)
                blk.hc_attn_fn.copy_(tn(blk.hc_attn_fn.shape) * sd_fn)
                blk.hc_attn_base.copy_(blk._make_hc_base_init(idx * 2).to(blk.hc_attn_base.device))
                blk.hc_attn_scale.fill_(0.10)
                if blk.has_ffn:
                    blk.hc_ffn_norm.fill_(1.0)
                    blk.hc_ffn_fn.copy_(tn(blk.hc_ffn_fn.shape) * sd_fn)
                    blk.hc_ffn_base.copy_(blk._make_hc_base_init(idx * 2 + 1).to(blk.hc_ffn_base.device))
                    blk.hc_ffn_scale.fill_(0.10)
            else:
                blk.resid_scale.fill_(1.1)
                blk.x0_scale.fill_(0.1)
                if blk.skip_scale is not None:
                    blk.skip_scale.fill_(1.0)
            if blk.attn_sink is not None:
                blk.attn_sink.fill_(-2.0)
            blk.ve_gate.zero_()
            blk.diag_beta.copy_(blk._make_beta_init().to(blk.diag_beta.device))
            blk.q_norm.fill_(1.0)
            blk.k_norm.fill_(1.0)
            if blk.ss_gain is not None:
                blk.ss_gain.zero_()
            if blk.rec_lin is not None:
                blk.rec_lin.zero_()
                blk.rec_log.zero_()
            if blk.holo_logit is not None:
                blk.holo_logit.copy_(blk._make_holo_logit_init().to(blk.holo_logit.device))
                blk.holo_scale_q.fill_(1.0)
                blk.holo_scale_k.fill_(1.0)
                blk.atom_q.copy_(blk._make_atom_init().to(blk.atom_q.device))
                blk.atom_k.copy_(blk._make_atom_init().to(blk.atom_k.device))
            if blk.use_lexsym_init and blk.use_holo:
                q_sz = blk.H // 4
                wq_v = blk.w_q.weight.view(blk.H, blk.hd, -1)
                wk_v = blk.w_k.weight.view(blk.KV, blk.hd, -1)
                wk_v[q_sz:, blk.r_dim:, :].copy_(wq_v[q_sz:, blk.r_dim:, :])
            if blk.k_sink is not None:
                blk.k_sink.zero_()
            if blk.w_ctw0 is not None:
                blk.w_ctw0.copy_(
                    (torch.eye(blk.H, device=blk.w_ctw0.device, dtype=blk.w_ctw0.dtype) * blk.ctw0_diag_init).reshape(-1)
                )
                blk.b_ctw0.fill_(blk.ctw0_bias_init)
                blk.w_ctw1.zero_()
                blk.b_ctw1.zero_()
                blk.s_iso.fill_(blk.s_iso_init)
            blk.input_layernorm.fill_(1.0)
            blk.post_gau_layernorm.fill_(1.0)
        self._ws_dirty = True

    def _resolve_aux_masks(self, ids_flat, doc_keep, log_pos, sink_local):
        dk_flat = doc_keep.reshape(-1)
        sink_global = ~dk_flat
        if sink_local is None:
            eot_id = int(self.c.get("eot_id", -1))
            sink_local = (sink_global | (ids_flat == eot_id)) if eot_id >= 0 else sink_global
        else:
            sink_local = sink_local.reshape(-1)
        if log_pos is None:
            N = ids_flat.shape[0]
            if N == 0:
                log_pos = torch.zeros(0, dtype=torch.float32, device=ids_flat.device)
            else:
                s_flat = sink_global.clone()
                s_flat[0] = True
                pos_starts = torch.nonzero(s_flat).reshape(-1)
                seg_id = torch.cumsum(s_flat.to(torch.long), dim=0) - 1
                pos_ids = torch.arange(N, dtype=torch.long, device=ids_flat.device) - pos_starts[seg_id]
                log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
        else:
            log_pos = log_pos.reshape(-1)
        return dk_flat, log_pos, sink_global, sink_local

    def _build_enc_kv(
        self,
        x_enc_src: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cos_vo,
        sin_vo,
        lp_flat: torch.Tensor,
        sink_global: torch.Tensor,
        w_kv_enc_leaf=None,
        direct_leaf: bool = False,
    ):
        N = x_enc_src.shape[0]
        dt = x_enc_src.dtype
        eps = float(self.c["eps"])
        r_dim = int(self.c.get("rope_dim", 32))
        h_enc = TK.fused_rms_norm(x_enc_src, self.enc_kv_norm, eps)
        if direct_leaf and (w_kv_enc_leaf is not None):
            kv_raw = F.linear(h_enc, w_kv_enc_leaf)
            k_raw, v_raw = kv_raw.split(self.EKV_enc, dim=-1)
        else:
            k_raw = F.linear(h_enc, self.w_k_enc.weight.to(dt))
            v_raw = F.linear(h_enc, self.w_v_enc.weight.to(dt))

        kf = F.rms_norm(k_raw.view(N, self.KV_enc, self.hd).float(), (self.hd,), eps=eps) * self.k_enc_norm.float().view(1, 1, self.hd)
        kf = apply_partial_rope_f32(kf, cos, sin, r_dim)
        has_rec = (r_dim == 32) and (N > 0) and (self.enc_rec_lin is not None)
        if has_rec:
            t_lin = (torch.exp(lp_flat.float()) - 1.0) * (16.0 / 65536.0)
            t_log = lp_flat.float() * (1.0 / 8.31801025)
            kf = kf.clone()
            kf[:, :, 15] = t_lin[:, None] * (1.0 + self.enc_rec_lin.float()[None, :])
            kf[:, :, 31] = t_log[:, None] * (1.0 + self.enc_rec_log.float()[None, :])

        v_enc = v_raw.view(N, self.KV_enc, self.hd).contiguous()
        if N > 0:
            sm = sink_global.view(N, 1, 1)
            ks_f = self.enc_k_sink.view(1, self.KV_enc, self.hd).float().expand(N, self.KV_enc, self.hd)
            if has_rec:
                ks_f = ks_f.clone()
                ks_f[:, :, 15] = ks_f[:, :, 15] + t_lin[:, None] * (1.0 + self.enc_rec_lin.float()[None, :])
                ks_f[:, :, 31] = ks_f[:, :, 31] + t_log[:, None] * (1.0 + self.enc_rec_log.float()[None, :])
            k_enc = torch.where(sm, ks_f.to(dt), kf.to(dt)).contiguous()
            v_enc = torch.where(sm, torch.zeros_like(v_enc), v_enc).contiguous()
        else:
            k_enc = kf.to(dt).contiguous()

        if self.use_vo_rope and cos_vo is not None:
            v_enc = TK.apply_vo_rope(v_enc, cos_vo, sin_vo, inverse=False)
        return k_enc, v_enc

    def hidden(
        self,
        ids_flat,
        cos,
        sin,
        doc_keep,
        cu_seqlens,
        max_seqlen: int,
        log_pos=None,
        sink_local=None,
        bf16_layer_views=None,
        w_ve_all_leaf=None,
        w_kv_enc_leaf=None,
        return_mid: bool = False,
    ):
        use_bf16 = (
            ids_flat.is_cuda
            or os.environ.get("NANOTB_CPU_BF16_TEST", "0") == "1"
            or (TK._TRITON_CPU and TK._HAS_TRITON)
        )
        dt = torch.bfloat16 if use_bf16 else torch.float32
        if self.use_surf_emb and self.surf_proj is not None and self.surf_w is not None:
            eff_emb = self.embed.weight.to(dt) + (
                self.surf_w.to(dt) * (self.surf_feats.to(dt) @ self.surf_proj.to(dt))
            )
            raw = F.embedding(ids_flat, eff_emb)
        else:
            raw = self.embed(ids_flat).to(dt)
        N, D = raw.shape
        dk_flat, lp_flat, sink_global, sink_loc = self._resolve_aux_masks(ids_flat, doc_keep, log_pos, sink_local)
        cos_vo, sin_vo = extract_vo_rope_cs(cos, sin) if self.use_vo_rope else (None, None)
        do_drop = self.training and (self.drop_p > 0.0)

        L = len(self.layers)
        mid_idx = max(0, (L // 2) - 1)
        x_mid = None
        use_triton_fast = (
            L > 0
            and TK._use_triton(raw)
            and dt == torch.bfloat16
            and int(self.c["head_dim"]) == 64
            and int(self.c.get("rope_dim", 32)) in (0, 32)
            and int(self.c.get("gate_groups", 2)) in (1, 2)
            and all(not (blk.do_shift and not blk.use_holo) for blk in self.layers)
        )

        if self.use_engram and self.engram_table is not None and N > 0:
            eng_idx = self._compute_engram_indices(ids_flat, dk_flat).reshape(-1)
            if torch.is_grad_enabled() and self._engram_gather_fn is not None:
                e_cat = self._engram_gather_fn(eng_idx).to(dt).view(N, -1)
            else:
                e_cat = self.engram_table.index_select(0, eng_idx).to(dt).view(N, -1)
            eps_e = float(self.c["eps"])
            e_norm = TK.fused_rms_norm(e_cat, self.engram_norm, eps_e) if use_triton_fast else rms_norm(e_cat, self.engram_norm, eps_e)
            raw = raw + F.linear(e_norm, self.w_eng.weight.to(dt)) * self.engram_gate.to(dt)

        if use_triton_fast:
            direct_leaf = (bf16_layer_views is not None) and (w_ve_all_leaf is not None)
            if direct_leaf:
                w_ve_all = w_ve_all_leaf
                w_ve_params = ()
            else:
                if torch.is_grad_enabled() or self._ws_dirty or self._packed_ws is None:
                    ws = self._refresh_packed_bf16()
                else:
                    ws = self._packed_ws
                w_ve_all = ws["w_ve_all"]
                w_ve_params = ws["w_ve_params"]

            holo_cs = TK.get_holo_cs(raw.device)
            x0 = TK.fused_rms_norm(raw, self.emb_norm, float(self.c["eps"]))
            ve_all = TK._VEAllProjFn.apply(x0, w_ve_all, self.layers[0].EKV, direct_leaf, *w_ve_params)
            ve_all_det = ve_all.detach()
            dve_box = [None]
            k_enc, v_enc = None, None

            if self.use_mhc:
                xs = raw.unsqueeze(1).expand(N, self.S_mhc, D).contiguous()
            else:
                x = raw
                skips = []
                n_enc_u = L // 2

            for i, blk in enumerate(self.layers):
                sk_mask = sink_global if blk.window < 0 else sink_loc
                if direct_leaf:
                    lv = bf16_layer_views[i]
                    if blk.has_ffn:
                        W_uvqk_l, W_o_l, W_gu_l, W_down_l = lv
                    else:
                        W_uvqk_l, W_o_l = lv
                        W_gu_l = W_down_l = None
                else:
                    W_uvqk_l = ws["w_uvqk"][i]
                    W_o_l = ws["w_o"][i]
                    W_gu_l = ws["w_gu"][i]
                    W_down_l = ws["w_down"][i]

                if self.use_mhc:
                    x_in, h_post_a, M_res_a = hc_mixes_fn(
                        xs, blk.hc_attn_norm, blk.hc_attn_fn, blk.hc_attn_base, blk.hc_attn_scale, blk.eps
                    )
                    h = TK.fused_rms_norm(x_in, blk.input_layernorm, blk.eps)
                else:
                    sk = skips.pop() if (blk.use_skip and skips) else None
                    h = TK.fused_gg_res_mix_norm(
                        x, x0, sk, blk.resid_scale, blk.x0_scale,
                        blk.skip_scale if sk is not None else None,
                        blk.input_layernorm, blk.eps,
                    )

                proj, q, k, v = TK._GGPreFn.apply(
                    h,
                    ve_all if i == 0 else None,
                    ve_all_det, dve_box,
                    W_uvqk_l,
                    None if direct_leaf else blk.w_u.weight,
                    None if direct_leaf else blk.w_v.weight,
                    None if direct_leaf else blk.w_q.weight,
                    None if direct_leaf else blk.w_k.weight,
                    blk.ve_gate, blk.q_norm, blk.k_norm,
                    blk.ss_gain, blk.rec_lin, blk.rec_log,
                    blk.holo_logit, blk.holo_scale_q, blk.holo_scale_k, blk.atom_q, blk.atom_k, blk.k_sink,
                    holo_cs, cos, sin, dk_flat, lp_flat, sk_mask,
                    blk.layer_idx, blk.H, blk.KV, blk.g_u, blk.r_dim, blk.veg_dim,
                    blk.use_holo, blk.use_lexmix_v, direct_leaf, blk.eps,
                )

                v_attn = TK.apply_vo_rope(v, cos_vo, sin_vo, inverse=False) if blk.use_vo_rope else v
                if blk.is_ced_dual and (k_enc is not None):
                    av = ced_dual_varlen_attn(q, k, v_attn, k_enc, v_enc, blk.attn_sink, cu_seqlens, max_seqlen, blk.window)
                else:
                    av = gau_varlen_attn(q, k, v_attn, cu_seqlens, max_seqlen, blk.window)
                av_rel = TK.apply_vo_rope(av, cos_vo, sin_vo, inverse=True) if blk.use_vo_rope else av

                a_out = TK._GGPostSingleFn.apply(
                    proj, av_rel, v, blk.diag_beta,
                    blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                    W_o_l, None if direct_leaf else blk.w_o.weight,
                    blk.post_gau_layernorm,
                    blk.H, blk.KV, blk.g_u, blk.use_ctw, direct_leaf, blk.eps,
                )
                if do_drop:
                    a_out = F.dropout(a_out, p=self.drop_p, training=True)

                if self.use_mhc:
                    xs = hc_apply_update(xs, a_out, h_post_a, M_res_a)
                    if blk.has_ffn:
                        x_in_f, h_post_f, M_res_f = hc_mixes_fn(
                            xs, blk.hc_ffn_norm, blk.hc_ffn_fn, blk.hc_ffn_base, blk.hc_ffn_scale, blk.eps
                        )
                        f_norm = TK.fused_rms_norm(x_in_f, blk.ffn_layernorm, blk.eps)
                        f_out = TK.fused_clamped_swiglu_ffn(
                            f_norm, W_gu_l,
                            None if direct_leaf else blk.w_gate.weight,
                            None if direct_leaf else blk.w_up.weight,
                            W_down_l,
                            None if direct_leaf else blk.w_down.weight,
                            limit=blk.swiglu_limit,
                            direct_leaf=direct_leaf,
                        )
                        if do_drop:
                            f_out = F.dropout(f_out, p=self.drop_p, training=True)
                        xs = hc_apply_update(xs, f_out, h_post_f, M_res_f)
                else:
                    x = x + a_out
                    if blk.has_ffn:
                        f_norm = TK.fused_rms_norm(x, blk.ffn_layernorm, blk.eps)
                        f_out = TK.fused_clamped_swiglu_ffn(
                            f_norm, W_gu_l,
                            None if direct_leaf else blk.w_gate.weight,
                            None if direct_leaf else blk.w_up.weight,
                            W_down_l,
                            None if direct_leaf else blk.w_down.weight,
                            limit=blk.swiglu_limit,
                            direct_leaf=direct_leaf,
                        )
                        if do_drop:
                            f_out = F.dropout(f_out, p=self.drop_p, training=True)
                        x = x + f_out
                    if i < n_enc_u:
                        skips.append(x)

                if return_mid and i == mid_idx:
                    x_mid = xs.mean(dim=1) if self.use_mhc else x

                if self.use_ced and i == self.L_enc - 1:
                    x_enc_src = xs.mean(dim=1) if self.use_mhc else x
                    k_enc, v_enc = self._build_enc_kv(
                        x_enc_src, cos, sin, cos_vo, sin_vo, lp_flat, sink_global,
                        w_kv_enc_leaf=w_kv_enc_leaf, direct_leaf=direct_leaf,
                    )

            x_final = xs.mean(dim=1) if self.use_mhc else x
            h_final = TK.fused_rms_norm(x_final, self.norm, float(self.c["eps"]))
            if return_mid:
                if x_mid is None:
                    x_mid = x_final
                h_mid = F.rms_norm(x_mid.float(), (D,), eps=float(self.c["eps"])).to(h_final.dtype)
                return h_final, h_mid
            return h_final

        # Eager / CPU exact reference path
        x0 = rms_norm(raw, self.emb_norm, float(self.c["eps"]))
        k_enc, v_enc = None, None
        if self.use_mhc:
            xs = raw.unsqueeze(1).expand(N, self.S_mhc, D).contiguous()
        else:
            x = raw
            skips = []
            n_enc_u = L // 2

        for i, blk in enumerate(self.layers):
            sk_mask = sink_global if blk.window < 0 else sink_loc
            if self.use_mhc:
                x_in, h_post_a, M_res_a = hc_mixes_fn(
                    xs, blk.hc_attn_norm, blk.hc_attn_fn, blk.hc_attn_base, blk.hc_attn_scale, blk.eps
                )
                h = rms_norm(x_in, blk.input_layernorm, blk.eps)
            else:
                sk = skips.pop() if (blk.use_skip and skips) else None
                x_mix = x * blk.resid_scale.to(dt) + x0 * blk.x0_scale.to(dt)
                if sk is not None:
                    x_mix = x_mix + sk * blk.skip_scale.to(dt)
                h = rms_norm(x_mix, blk.input_layernorm, blk.eps)

            u, v, q, k = gau_pre_from_h(
                h, x0,
                blk.w_u.weight, blk.w_v.weight, blk.w_q.weight, blk.w_k.weight, blk.w_ve.weight,
                blk.ve_gate, blk.q_norm, blk.k_norm,
                blk.ss_gain, blk.rec_lin, blk.rec_log,
                blk.holo_logit, blk.holo_scale_q, blk.holo_scale_k, blk.atom_q, blk.atom_k, blk.k_sink,
                cos, sin, dk_flat, lp_flat, sk_mask,
                blk.H, blk.KV, blk.hd, blk.r_dim, blk.veg_dim,
                blk.do_shift, blk.use_holo, blk.use_lexmix_v, blk.eps,
            )
            v_attn = TK.apply_vo_rope(v, cos_vo, sin_vo, inverse=False) if blk.use_vo_rope else v
            if blk.is_ced_dual and (k_enc is not None):
                av = ced_dual_varlen_attn(q, k, v_attn, k_enc, v_enc, blk.attn_sink, cu_seqlens, max_seqlen, blk.window)
            else:
                av = gau_varlen_attn(q, k, v_attn, cu_seqlens, max_seqlen, blk.window)
            av_rel = TK.apply_vo_rope(av, cos_vo, sin_vo, inverse=True) if blk.use_vo_rope else av

            a_out = gau_post_single(
                u, av_rel, v, blk.diag_beta, blk.w_o.weight, blk.post_gau_layernorm,
                blk.KV, blk.G_q, blk.g_u, blk.hd, blk.eps,
                blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
            )
            if self.use_mhc:
                xs = hc_apply_update(xs, a_out, h_post_a, M_res_a)
                if blk.has_ffn:
                    x_in_f, h_post_f, M_res_f = hc_mixes_fn(
                        xs, blk.hc_ffn_norm, blk.hc_ffn_fn, blk.hc_ffn_base, blk.hc_ffn_scale, blk.eps
                    )
                    f_norm = rms_norm(x_in_f, blk.ffn_layernorm, blk.eps)
                    f_out = TK.fused_clamped_swiglu_ffn(
                        f_norm, None, blk.w_gate.weight, blk.w_up.weight, None, blk.w_down.weight,
                        limit=blk.swiglu_limit, direct_leaf=False,
                    )
                    xs = hc_apply_update(xs, f_out, h_post_f, M_res_f)
            else:
                x = x + a_out
                if blk.has_ffn:
                    f_norm = rms_norm(x, blk.ffn_layernorm, blk.eps)
                    f_out = TK.fused_clamped_swiglu_ffn(
                        f_norm, None, blk.w_gate.weight, blk.w_up.weight, None, blk.w_down.weight,
                        limit=blk.swiglu_limit, direct_leaf=False,
                    )
                    x = x + f_out
                if i < n_enc_u:
                    skips.append(x)

            if return_mid and i == mid_idx:
                x_mid = xs.mean(dim=1) if self.use_mhc else x

            if self.use_ced and i == self.L_enc - 1:
                x_enc_src = xs.mean(dim=1) if self.use_mhc else x
                k_enc, v_enc = self._build_enc_kv(
                    x_enc_src, cos, sin, cos_vo, sin_vo, lp_flat, sink_global,
                    w_kv_enc_leaf=None, direct_leaf=False,
                )

        x_final = xs.mean(dim=1) if self.use_mhc else x
        h_final = rms_norm(x_final, self.norm, float(self.c["eps"]))
        if return_mid:
            if x_mid is None:
                x_mid = x_final
            h_mid = F.rms_norm(x_mid.float(), (D,), eps=float(self.c["eps"])).to(h_final.dtype)
            return h_final, h_mid
        return h_final


MHGAULayer = MHGAUCEDLayer
MHGAU = MHGAUCED


def doc_boundaries_and_pos(ids_2d, eos_id: int = EOS_ID):
    """ids [B, T] -> (cu_seqlens int32, max_len int, pos_ids long [B*T], doc_keep bool [B*T])."""
    B, T = ids_2d.shape
    N = B * T
    dev = ids_2d.device
    if N == 0:
        return (
            torch.zeros(1, dtype=torch.int32, device=dev),
            0,
            torch.zeros(0, dtype=torch.long, device=dev),
            torch.zeros(0, dtype=torch.bool, device=dev),
        )
    starts = torch.zeros(B, T, dtype=torch.bool, device=dev)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    s_flat = starts.reshape(-1)
    pos_starts = torch.nonzero(s_flat).reshape(-1)
    cu = torch.cat([pos_starts.to(torch.int32), torch.tensor([N], dtype=torch.int32, device=dev)])
    max_len = int((cu[1:] - cu[:-1]).max())
    seg_id = torch.cumsum(s_flat.to(torch.long), dim=0) - 1
    pos_ids = torch.arange(N, dtype=torch.long, device=dev) - pos_starts[seg_id]
    doc_keep = ~s_flat
    return cu, max_len, pos_ids, doc_keep


def doc_boundaries_and_pos_np(ids_2d: np.ndarray, eos_id: int = EOS_ID):
    B, T = ids_2d.shape
    N = B * T
    if N == 0:
        return (
            np.zeros(1, dtype=np.int32),
            0,
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=bool),
        )
    starts = np.zeros((B, T), dtype=bool)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    s_flat = starts.reshape(-1)
    pos_starts = np.flatnonzero(s_flat)
    cu = np.empty(len(pos_starts) + 1, dtype=np.int32)
    cu[:-1] = pos_starts
    cu[-1] = N
    max_len = int((cu[1:] - cu[:-1]).max())
    seg_id = np.cumsum(s_flat, dtype=np.int64) - 1
    pos_ids = np.arange(N, dtype=np.int64) - pos_starts[seg_id]
    doc_keep = ~s_flat
    return cu, max_len, pos_ids, doc_keep


def build_vocab_role_tables(tok, vocab_size: int, bos_id, eos_id: int):
    is_ident = np.zeros(vocab_size, dtype=bool)
    has_lt_gt = np.zeros(vocab_size, dtype=bool)
    pb = [b""] * vocab_size
    specials_set = set()
    if isinstance(tok, CopyTikTok):
        pb = list(tok.pb[:vocab_size])
        specials_set = set(tok.special_tokens.values())
        eh_id = tok.token_to_id("<|end_header_id|>")
        eot_id = tok.token_to_id("<|eot_id|>")
    else:
        eh_id = tok.token_to_id("<|end_header_id|>")
        eot_id = tok.token_to_id("<|eot_id|>")
        for tid in range(vocab_size):
            s = tok.id_to_token(tid)
            if s is not None:
                pb[tid] = s.encode("utf-8", errors="ignore")
    if bos_id is not None and 0 <= int(bos_id) < vocab_size:
        specials_set.add(int(bos_id))
    if eos_id is not None and 0 <= int(eos_id) < vocab_size:
        specials_set.add(int(eos_id))
    if eh_id is not None:
        specials_set.add(int(eh_id))
    if eot_id is not None:
        specials_set.add(int(eot_id))

    for tid in range(vocab_size):
        if tid in specials_set:
            has_lt_gt[tid] = True
            continue
        b = pb[tid]
        if not b:
            continue
        if b"<" in b or b">" in b:
            has_lt_gt[tid] = True
        for ch in b:
            if (65 <= ch <= 90) or (97 <= ch <= 122) or ch == 95:
                is_ident[tid] = True
                break
    return {
        "pb": pb,
        "is_ident": is_ident,
        "has_lt_gt": has_lt_gt,
        "eh_id": -1 if eh_id is None else int(eh_id),
        "eot_id": -1 if eot_id is None else int(eot_id),
        "bos_id": -1 if bos_id is None else int(bos_id),
        "eos_id": int(eos_id),
    }


def compute_causal_role_and_reset(
    ids_list,
    role_tbl: dict,
    w_think_ident: float = 0.12,
    w_tool_ident: float = 0.90,
    w_tool_other: float = 0.50,
):
    n = len(ids_list)
    w = np.zeros(n, dtype=np.float32)
    reset_on_tgt = np.zeros(n, dtype=np.bool_)
    if n <= 1:
        return w, reset_on_tgt
    pb = role_tbl["pb"]
    is_ident = role_tbl["is_ident"]
    has_lt_gt = role_tbl["has_lt_gt"]
    eh_id = role_tbl["eh_id"]
    eot_id = role_tbl["eot_id"]
    bos_id = role_tbl["bos_id"]
    eos_id = role_tbl["eos_id"]
    V = len(pb)

    role = 0
    sub = 0
    in_hdr = False
    tag_win = 0
    tail = b""
    prev_id = int(ids_list[0])
    if prev_id == eos_id or prev_id == bos_id:
        reset_on_tgt[0] = True
    elif 0 <= prev_id < V and has_lt_gt[prev_id]:
        b0 = pb[prev_id]
        tag_win = 10
        tail = b0[-64:]
        if tail.endswith(b"<|start_header_id|>"):
            in_hdr = True

    for i in range(1, n):
        tid = int(ids_list[i])
        if tid < 0 or tid >= V or tid == eos_id or tid == bos_id:
            if tid == eos_id or tid == bos_id:
                reset_on_tgt[i] = True
                role = 0
                sub = 0
                in_hdr = False
                tag_win = 0
                tail = b""
            prev_id = tid
            continue

        is_ctrl = False
        if has_lt_gt[tid] or in_hdr:
            tag_win = 10 if has_lt_gt[tid] else max(tag_win, 4)
        if tag_win > 0:
            b_tok = pb[tid]
            tail = (tail + b_tok)[-64:]
            tag_win -= 1
            if tail.endswith(b"<|start_header_id|>"):
                in_hdr = True
                is_ctrl = True
            elif tid == eot_id or tail.endswith(b"<|im_end|>"):
                role = 0
                sub = 0
                in_hdr = False
                is_ctrl = True
            elif tid == eh_id:
                in_hdr = False
                is_ctrl = True
                if tail.endswith(b"<|start_header_id|>assistant<|end_header_id|>") or tail.endswith(b"assistant<|end_header_id|>"):
                    role = 1
                    sub = 0
                elif tail.endswith(b"<|start_header_id|>user<|end_header_id|>") or tail.endswith(b"user<|end_header_id|>"):
                    role = 2
                    sub = 0
                elif tail.endswith(b"<|start_header_id|>system<|end_header_id|>") or tail.endswith(b"system<|end_header_id|>"):
                    role = 3
                    sub = 0
                else:
                    role = 4
                    sub = 0
            elif not in_hdr:
                chk_len = len(b_tok) + 16
                recent = tail[-chk_len:]
                if b"<|im_start|>system" in recent:
                    role, sub = 3, 0
                elif b"<|im_start|>assistant" in recent:
                    role, sub = 1, 0
                elif b"<|im_start|>user" in recent:
                    role, sub = 2, 0
                elif b"<|im_start|>tool" in recent:
                    role, sub = 4, 0
                elif b"<think>" in recent:
                    sub = 1
                elif sub == 1 and b"</think>" in recent:
                    sub, is_ctrl = 0, True
                elif b"<tool_call>" in recent:
                    sub = 2
                elif sub == 2 and b"</tool_call>" in recent:
                    sub, is_ctrl = 0, True
                elif b"<tool_response>" in recent:
                    sub = 3
                elif sub == 3 and b"</tool_response>" in recent:
                    sub, is_ctrl = 0, True

        if prev_id == eos_id or in_hdr or is_ctrl:
            w[i] = 0.0
            prev_id = tid
            continue

        ident = bool(is_ident[tid])
        if sub == 2:
            w[i] = 1.0
        elif sub == 1:
            w[i] = w_think_ident if ident else 0.0
        elif sub == 3 or role == 4:
            w[i] = w_tool_ident if ident else w_tool_other
        elif role == 3:
            w[i] = 0.0
        elif role == 1:
            w[i] = 0.65 if ident else 0.20
        elif role == 2:
            w[i] = 0.75 if ident else 0.30
        else:
            w[i] = 0.65 if ident else 0.25
        prev_id = tid
    return w, reset_on_tgt


def compute_causal_target_weights(ids_list, role_tbl: dict, w_ctx_ident: float = 0.25) -> np.ndarray:
    w, _ = compute_causal_role_and_reset(ids_list, role_tbl)
    return w


def _damped_hyperball_step(W_cur, W0, pn_ref, g, lr: float, decay: float, gn_floor: float = 0.04):
    W_base = W0 + (1.0 - decay) * (W_cur - W0)
    gn = torch.linalg.matrix_norm(g, keepdim=True)
    step_dir = g / (gn + gn_floor)
    W_new = W_base - (lr * pn_ref) * step_dir
    return W_new * (pn_ref / torch.linalg.matrix_norm(W_new, keepdim=True).clamp(min=1e-8))


def _precompute_chunk_sched(w_np: np.ndarray, reset_np: np.ndarray, T: int, chunk: int):
    sched = []
    for a in range(0, T, chunk):
        b = min(a + chunk, T)
        if b >= T:
            sched.append((a, b, False, 0, 0.0, False))
            continue
        r_sl = reset_np[a + 1 : b + 1]
        has_rst = bool(r_sl.any())
        rst_pos = (int(np.flatnonzero(r_sl)[-1]) + 1) if has_rst else 0
        w_sl = w_np[a + 1 + rst_pos : b + 1]
        m = b - a
        w_sum = float(w_sl.sum()) if len(w_sl) > 0 else 0.0
        eff_gate = w_sum / float(max(1, m))
        sched.append((a, b, has_rst, rst_pos, eff_gate, w_sum > 1e-6))
    return sched


def dyn_logits_from_h_static(
    Wh0: torch.Tensor,
    h_static: torch.Tensor,
    ids_1d: torch.Tensor,
    w_tgt: torch.Tensor,
    w_np: np.ndarray,
    reset_np: np.ndarray,
    head_fisher: torch.Tensor,
    dyn_cfg: dict,
    bij_lut: torch.Tensor = None,
) -> torch.Tensor:
    """Zero-autograd, zero-GPU-sync chunked causal dynamic evaluation (`Krause et al. 2017, 2019`)."""
    T, D = h_static.shape
    dt = h_static.dtype
    V = Wh0.shape[0]
    dev = h_static.device
    out = torch.empty((T, V), dtype=torch.float32, device=dev)
    if T == 0:
        return out

    head_mode = str(dyn_cfg.get("head_mode", "sph_multits"))
    chunk = max(64, int(dyn_cfg.get("chunk", 128)))
    eta_u = float(dyn_cfg.get("eta_ultra", 0.0))
    eta_f = float(dyn_cfg.get("eta_fast", 0.0))
    eta_s = float(dyn_cfg.get("eta_slow", 0.0))
    lr_head = float(dyn_cfg.get("lr_head", 0.0))
    gamma_conj = float(dyn_cfg.get("gamma_conj", 0.0))
    gamma_neg = float(dyn_cfg.get("gamma_neg", 1.0))
    r0_pow = float(dyn_cfg.get("r0_pow", 1.0))

    active_sph = (head_mode == "sph_multits") and ((eta_u + eta_f + eta_s) > 0.0)
    active_frob = (head_mode == "frob") and (lr_head > 0.0)
    if (not active_sph and not active_frob) or T <= chunk:
        W_dt = Wh0.to(dt)
        for i in range(0, T, 4096):
            out[i : i + 4096] = (h_static[i : i + 4096] @ W_dt.t()).float()
        return out

    sched = _precompute_chunk_sched(w_np, reset_np, T, chunk)
    neg_ones = torch.full((chunk, 1), -1.0, dtype=torch.float32, device=dev)

    if active_frob:
        decay = float(dyn_cfg.get("decay", 0.05))
        min_w_denom = float(dyn_cfg.get("min_w_denom", 8.0))
        Wh = Wh0.clone()
        pn_Wh = torch.linalg.matrix_norm(Wh0, keepdim=True).clamp(min=1e-8)
        frob_fsh = (head_fisher * 2.236068).clamp(0.40, 2.00) if head_fisher is not None else None
        for a, b, has_rst, rst_pos, _, do_upd in sched:
            m = b - a
            Wh_dt = Wh.to(dt)
            h_c = h_static[a:b]
            logits_c = (h_c @ Wh_dt.t()).float()
            out[a:b] = logits_c
            if b < T:
                if has_rst:
                    Wh.copy_(Wh0)
                if do_upd:
                    tgt_c = ids_1d[a + 1 : b + 1]
                    wc = w_tgt[a + 1 : b + 1]
                    if rst_pos > 0:
                        wc = wc.clone()
                        wc[:rst_pos] = 0.0
                    w_sum = wc.sum().clamp(min=min_w_denom)
                    dl = torch.softmax(logits_c, dim=-1)
                    dl.scatter_add_(1, tgt_c[:, None], neg_ones[:m])
                    dl.mul_((wc / w_sum)[:, None])
                    g_Wh = torch.mm(dl.to(dt).t(), h_c).float()
                    if frob_fsh is not None:
                        g_Wh.mul_(frob_fsh[:, None])
                    Wh = _damped_hyperball_step(Wh, Wh0, pn_Wh, g_Wh, lr_head, decay)
        return out

    dec_u = float(dyn_cfg.get("dec_ultra", 0.28))
    dec_f = float(dyn_cfg.get("dec_fast", 0.065))
    dec_s = float(dyn_cfg.get("dec_slow", 0.005))
    max_rel_tan = float(dyn_cfg.get("max_rel_tan", 0.28))
    step_clip_rel = float(dyn_cfg.get("step_clip_rel", 0.35))
    sat_scale = 0.5 * float(D)
    inv_D = 1.0 / float(D)
    use_conj = (gamma_conj > 0.0) and (bij_lut is not None)

    r0_head = torch.linalg.vector_norm(Wh0, dim=-1, keepdim=True).clamp(min=1e-10)
    r0_step = r0_head if abs(r0_pow - 1.0) < 1e-6 else r0_head.pow(r0_pow)
    w0_unit = (Wh0 / r0_head).contiguous()
    acc_g2 = torch.zeros(V, dtype=torch.float32, device=dev)
    phi_prior = (
        head_fisher.contiguous()
        if head_fisher is not None
        else torch.ones(V, dtype=torch.float32, device=dev)
    )

    use_triton_sph = (
        TK._use_triton(Wh0)
        and (dt == torch.bfloat16)
        and (D <= 2048)
        and (not bool(dyn_cfg.get("force_eager_sph", False)))
        and hasattr(TK, "fused_sph_multits_readout_update")
    )

    if use_triton_sph:
        Wh0_c = Wh0.contiguous()
        Wh0_bf16 = Wh0_c.to(dt).contiguous()
        W_cur_bf16 = Wh0_bf16.clone()
        W_cur_t = W_cur_bf16.t()  # (D, V) with stride (1, D)
        r0_head_1d = r0_head.squeeze(-1).contiguous()
        r0_step_1d = r0_step.squeeze(-1).contiguous()
        delta_u = torch.zeros_like(Wh0_c)
        delta_f = torch.zeros_like(Wh0_c)
        delta_s = torch.zeros_like(Wh0_c)

        for a, b, has_rst, rst_pos, eff_gate, do_upd in sched:
            m = b - a
            h_c = h_static[a:b]
            logits_c = torch.mm(h_c, W_cur_t).float()
            out[a:b] = logits_c
            if b >= T:
                break

            if has_rst:
                if eta_u > 0.0:
                    delta_u.zero_()
                if eta_f > 0.0:
                    delta_f.zero_()
                if eta_s > 0.0:
                    delta_s.zero_()
                acc_g2.zero_()
                if not do_upd:
                    W_cur_bf16.copy_(Wh0_bf16)
                    continue

            if not do_upd:
                continue

            tgt_c = ids_1d[a + 1 : b + 1]
            wc = w_tgt[a + 1 : b + 1]
            if rst_pos > 0:
                wc = wc.clone()
                wc[:rst_pos] = 0.0

            inv_m = 1.0 / float(max(1, m))
            probs_c = torch.softmax(logits_c, dim=-1)
            if abs(gamma_neg - 1.0) > 1e-6:
                probs_c.mul_(gamma_neg)
            if use_conj:
                ct_c = bij_lut.index_select(0, tgt_c)
                has_c = ct_c >= 0
                tgt_sub = torch.where(has_c, -(1.0 - gamma_conj), -1.0).unsqueeze(1)
                conj_sub = torch.where(has_c, -gamma_conj, 0.0).unsqueeze(1)
                dl = probs_c
                dl.scatter_add_(1, tgt_c[:, None], tgt_sub)
                dl.scatter_add_(1, ct_c.clamp(min=0)[:, None], conj_sub)
            else:
                dl = probs_c
                dl.scatter_add_(1, tgt_c[:, None], neg_ones[:m])
            dl.mul_((wc * inv_m)[:, None])

            g_raw = torch.mm(dl.to(dt).t(), h_c)
            inv_h_rms_t = h_c.float().square().mean().clamp(min=1e-12).rsqrt()
            TK.fused_sph_multits_readout_update(
                g_raw=g_raw,
                inv_h_rms_t=inv_h_rms_t,
                Wh0=Wh0_c,
                w0_unit=w0_unit,
                r0_head_1d=r0_head_1d,
                r0_step_1d=r0_step_1d,
                phi_prior=phi_prior,
                acc_g2=acc_g2,
                delta_u=delta_u,
                delta_f=delta_f,
                delta_s=delta_s,
                W_cur_t=W_cur_t,
                eta_u=eta_u,
                eta_f=eta_f,
                eta_s=eta_s,
                mul_u=max(0.0, 1.0 - dec_u * eff_gate),
                mul_f=max(0.0, 1.0 - dec_f * eff_gate),
                mul_s=max(0.0, 1.0 - dec_s * eff_gate),
                sat_scale=sat_scale,
                step_clip_rel=step_clip_rel,
                max_rel_tan=max_rel_tan,
            )
        return out

    W_cur = Wh0.clone()
    delta_u = torch.zeros_like(Wh0) if eta_u > 0.0 else None
    delta_f = torch.zeros_like(Wh0) if eta_f > 0.0 else None
    delta_s = torch.zeros_like(Wh0) if eta_s > 0.0 else None

    for a, b, has_rst, rst_pos, eff_gate, do_upd in sched:
        m = b - a
        h_c = h_static[a:b]
        logits_c = (h_c @ W_cur.to(dt).t()).float()
        out[a:b] = logits_c
        if b >= T:
            break

        if has_rst:
            if delta_u is not None:
                delta_u.zero_()
            if delta_f is not None:
                delta_f.zero_()
            if delta_s is not None:
                delta_s.zero_()
            acc_g2.zero_()
            if not do_upd:
                W_cur.copy_(Wh0)
                continue

        if not do_upd:
            continue

        tgt_c = ids_1d[a + 1 : b + 1]
        wc = w_tgt[a + 1 : b + 1]
        if rst_pos > 0:
            wc = wc.clone()
            wc[:rst_pos] = 0.0

        inv_m = 1.0 / float(max(1, m))
        probs_c = torch.softmax(logits_c, dim=-1)
        if abs(gamma_neg - 1.0) > 1e-6:
            probs_c.mul_(gamma_neg)
        if use_conj:
            ct_c = bij_lut.index_select(0, tgt_c)
            has_c = ct_c >= 0
            tgt_sub = torch.where(has_c, -(1.0 - gamma_conj), -1.0).unsqueeze(1)
            conj_sub = torch.where(has_c, -gamma_conj, 0.0).unsqueeze(1)
            dl = probs_c
            dl.scatter_add_(1, tgt_c[:, None], tgt_sub)
            dl.scatter_add_(1, ct_c.clamp(min=0)[:, None], conj_sub)
        else:
            dl = probs_c
            dl.scatter_add_(1, tgt_c[:, None], neg_ones[:m])
        dl.mul_((wc * inv_m)[:, None])

        g_raw = torch.mm(dl.to(dt).t(), h_c).float()
        h_rms = h_c.float().square().mean().sqrt().clamp(min=1e-6)
        g = g_raw / h_rms

        acc_g2.add_(g.square().sum(dim=-1), alpha=inv_D)
        row_pre = phi_prior * torch.rsqrt(1.0 + sat_scale * acc_g2)
        u = (g * row_pre[:, None]) * r0_step

        u_perp = u - (u * w0_unit).sum(dim=-1, keepdim=True) * w0_unit
        u_norm = torch.linalg.vector_norm(u_perp, dim=-1, keepdim=True)
        u_perp.mul_(torch.clamp((step_clip_rel * r0_head) / u_norm.clamp(min=1e-12), max=1.0))

        delta_tot = None
        if delta_u is not None:
            delta_u.mul_(max(0.0, 1.0 - dec_u * eff_gate)).add_(u_perp, alpha=-eta_u)
            delta_tot = delta_u.clone()
        if delta_f is not None:
            delta_f.mul_(max(0.0, 1.0 - dec_f * eff_gate)).add_(u_perp, alpha=-eta_f)
            delta_tot = delta_f.clone() if delta_tot is None else delta_tot.add_(delta_f)
        if delta_s is not None:
            delta_s.mul_(max(0.0, 1.0 - dec_s * eff_gate)).add_(u_perp, alpha=-eta_s)
            delta_tot = delta_s.clone() if delta_tot is None else delta_tot.add_(delta_s)

        delta_tot.sub_((delta_tot * w0_unit).sum(dim=-1, keepdim=True) * w0_unit)
        d_norm = torch.linalg.vector_norm(delta_tot, dim=-1, keepdim=True)
        delta_tot.mul_(torch.clamp((max_rel_tan * r0_head) / d_norm.clamp(min=1e-12), max=1.0))
        W_new = Wh0 + delta_tot
        W_cur = W_new * (r0_head / torch.linalg.vector_norm(W_new, dim=-1, keepdim=True).clamp(min=1e-10))

    return out


def _blend_member_logits_inplace(
    acc_logp: torch.Tensor | None, lg_k: torch.Tensor, w_k: float, tau_k: float
) -> torch.Tensor:
    """In-place tiled log-probability ensemble blend (`4096`-row tiles, zero extra `[32K, 32K]` allocation)."""
    inv_tau = 1.0 / max(0.25, float(tau_k))
    lw = math.log(max(1e-8, float(w_k)))
    T = lg_k.shape[0]
    if acc_logp is None:
        for s in range(0, T, 4096):
            sl = lg_k[s : s + 4096]
            if abs(inv_tau - 1.0) > 1e-6:
                sl.mul_(inv_tau)
            lse = torch.logsumexp(sl, dim=-1, keepdim=True)
            sl.sub_(lse).add_(lw)
        return lg_k
    for s in range(0, T, 4096):
        sl = lg_k[s : s + 4096]
        if abs(inv_tau - 1.0) > 1e-6:
            sl.mul_(inv_tau)
        lse = torch.logsumexp(sl, dim=-1, keepdim=True)
        sl.sub_(lse).add_(lw)
        acc_sl = acc_logp[s : s + 4096]
        torch.logaddexp(acc_sl, sl, out=acc_sl)
    return acc_logp


def fuse_dual_depth_ptr_feat(h_final: torch.Tensor, h_mid: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Scale-equalized Dual-Depth (`L//2 + L-1`) pointer feature (`[N, 2*D]`, `sr-30/exp01` `#4d468e5`)."""
    D = int(h_final.shape[-1])
    hf_unit = F.rms_norm(h_final.float(), (D,), eps=eps).to(h_final.dtype)
    return torch.cat([hf_unit, h_mid.to(h_final.dtype)], dim=-1)


class _M:
    """Unified 4-stage strictly causal single-member inference wrapper (`sr-24/exp02`)."""

    def __init__(self, model: MHGAUCED, tok, device, context: int, dyn_cfg=None, head_fisher=None, pointer=None):
        self.model, self.tok, self.device = model, tok, device
        self._is_custom = isinstance(tok, CopyTikTok)
        self.dyn_cfg = dict(dyn_cfg) if dyn_cfg else {"enabled": False, "lr_head": 0.0}
        use_bos_sink = bool(self.dyn_cfg.get("use_bos_sink", True)) and self._is_custom
        cfg_bos = model.c.get("bos_id", None)
        self.bos_id = int(cfg_bos) if (use_bos_sink and cfg_bos is not None and int(cfg_bos) >= 0) else None
        self._tok_bos_id = int(cfg_bos) if (cfg_bos is not None and int(cfg_bos) >= 0) else -1
        self.eos_id = int(model.c.get("eos_id", EOS_ID))
        self.context = int(context)
        r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
        self.pointer = pointer
        self.bonus = None
        if self.dyn_cfg.get("bonus") and self._is_custom:
            self.bonus = RH.RenderCopyBonus().to(device).eval()
            self.bonus.load_state_dict(
                {k: torch.as_tensor(v, dtype=torch.float32, device=device) for k, v in self.dyn_cfg["bonus"].items()}
            )
        self.head_fisher = head_fisher.to(device=device, dtype=torch.float32) if head_fisher is not None else None
        V = int(model.c["vocab"])
        self._role_tbl = build_vocab_role_tables(tok, V, model.c.get("bos_id", BOS_ID), self.eos_id)
        cfg_eot = int(model.c.get("eot_id", -1))
        self.eot_id = cfg_eot if cfg_eot >= 0 else int(self._role_tbl.get("eot_id", -1))
        self._layout_rope = LayoutRoPE(
            tok,
            device,
            self.eot_id,
            r_dim,
            float(model.c["rope_theta"]),
            use_layout=bool(model.c.get("use_layout_rope", True)),
        )
        tc_enter = tok.token_to_id("<tool_call>")
        tc_leave = tok.token_to_id("</tool_call>")
        self._tc_enter = -1 if tc_enter is None else int(tc_enter)
        self._tc_leave = -1 if tc_leave is None else int(tc_leave)
        _, bij_np, _, _ = build_transducer_conjugate_tables(tok, V)
        self._bij_lut = (
            torch.from_numpy(bij_np).to(device=device, dtype=torch.long)
            if bool((bij_np >= 0).any())
            else None
        )

    def tokenize(self, text: str):
        if self._is_custom:
            return self.tok.encode(text)
        return self.tok.encode(text, add_special_tokens=False).ids

    def token_offsets(self, text: str):
        if self._is_custom:
            return self.tok.token_offsets(text)
        return self.tok.encode(text, add_special_tokens=False).offsets

    def detokenize(self, ids):
        if self._is_custom:
            return self.tok.decode(ids)
        return self.tok.decode(list(ids), skip_special_tokens=False)

    def compute_rope(self, ids_2d: torch.Tensor, pos_ids: torch.Tensor):
        return self._layout_rope(ids_2d, pos_ids)

    def _apply_pointer_1d(self, seq_1d: torch.Tensor, h_1d: torch.Tensor, logits_2d: torch.Tensor):
        if self.pointer is None or self._tc_enter < 0 or self._tc_leave < 0:
            return
        all_ix = RH.tool_call_positions(
            seq_1d, self._tc_enter, self._tc_leave, self.eot_id, eos_id=self.eos_id
        )
        if all_ix.numel() == 0:
            return
        state = self.pointer.prepare(seq_1d, h_1d, eos_id=self.eos_id, bos_id=self._tok_bos_id)
        for ix in all_ix.split(128):
            n = int(ix.numel())
            if n > 0:
                ix_pad = F.pad(ix, (0, 128 - n))
                lm_rows = logits_2d.index_select(0, ix_pad)
                m_rows = self.pointer(seq_1d, h_1d, ix_pad, lm_rows, state)
                logits_2d[ix] = m_rows[:n].to(logits_2d.dtype)

    @torch.no_grad()
    def logits(self, ids):
        ids_cpu = ids if not ids.is_cuda else ids.cpu()
        ids = ids.to(self.device)
        B, T = ids.shape
        assert T <= self.context

        eta_sum = (
            float(self.dyn_cfg.get("eta_ultra", 0.0))
            + float(self.dyn_cfg.get("eta_fast", 0.0))
            + float(self.dyn_cfg.get("eta_slow", 0.0))
            + float(self.dyn_cfg.get("lr_head", 0.0))
        )
        use_dyn = (
            bool(self.dyn_cfg.get("enabled", False))
            and eta_sum > 0.0
            and T > int(self.dyn_cfg.get("chunk", 128))
        )
        use_ptr = (self.pointer is not None) and bool(self.dyn_cfg.get("use_pointer", True))
        ptr_dual = use_ptr and int(self.pointer.key.weight.shape[1]) == 2 * int(self.model.c["hidden"])
        use_rc = (self.bonus is not None) and self._is_custom and bool(self.dyn_cfg.get("use_rendercopy", True))

        if not use_dyn:
            cu, _, pos_ids, doc_keep = doc_boundaries_and_pos(ids, eos_id=self.eos_id)
            cos, sin = self._layout_rope(ids, pos_ids)
            ids_flat = ids.reshape(-1)
            log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
            sink_local = (~doc_keep) | (ids_flat == self.eot_id) if self.eot_id >= 0 else (~doc_keep)
            if ptr_dual:
                h, h_mid = self.model.hidden(
                    ids_flat, cos, sin, doc_keep, cu, max(1, T),
                    log_pos=log_pos, sink_local=sink_local, return_mid=True,
                )
                h_ptr = fuse_dual_depth_ptr_feat(h, h_mid)
            else:
                h = self.model.hidden(
                    ids_flat, cos, sin, doc_keep, cu, max(1, T), log_pos=log_pos, sink_local=sink_local
                )
                h_ptr = h
            W = self.model.lm_head.weight.to(h.dtype)
            out = torch.empty(B * T, W.shape[0], dtype=torch.float32, device=self.device)
            for i in range(0, B * T, 4096):
                out[i : i + 4096] = (h[i : i + 4096] @ W.t()).float()
            if use_ptr or use_rc:
                for r in range(B):
                    out_r = out[r * T : (r + 1) * T]
                    if use_ptr:
                        self._apply_pointer_1d(ids[r], h_ptr[r * T : (r + 1) * T], out_r)
                    if use_rc:
                        RH.apply_rendercopy_bonus(ids_cpu[r].tolist(), self.tok, out_r, self.bonus)
            return out.view(B, T, -1)

        V = self.model.lm_head.weight.shape[0]
        Wh0 = self.model.lm_head.weight.detach().float()
        w_think_ident = float(self.dyn_cfg.get("w_think_ident", 0.12))
        outs = []
        for r in range(B):
            ids_r_2d = ids[r : r + 1]
            cu_r, _, pos_r, dk_r = doc_boundaries_and_pos(ids_r_2d, eos_id=self.eos_id)
            cos_r, sin_r = self._layout_rope(ids_r_2d, pos_r)
            ids_r_1d = ids_r_2d.reshape(-1)
            lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
            sl_r = (~dk_r) | (ids_r_1d == self.eot_id) if self.eot_id >= 0 else (~dk_r)
            if ptr_dual:
                h_static, h_mid = self.model.hidden(
                    ids_r_1d, cos_r, sin_r, dk_r, cu_r, max(1, T),
                    log_pos=lp_r, sink_local=sl_r, return_mid=True,
                )
                h_ptr_r = fuse_dual_depth_ptr_feat(h_static, h_mid)
            else:
                h_static = self.model.hidden(
                    ids_r_1d, cos_r, sin_r, dk_r, cu_r, max(1, T), log_pos=lp_r, sink_local=sl_r
                )
                h_ptr_r = h_static
            ids_r_list = ids_cpu[r].tolist()
            w_np, reset_np = compute_causal_role_and_reset(
                ids_r_list, self._role_tbl, w_think_ident=w_think_ident
            )
            w_tgt = torch.from_numpy(w_np).to(device=self.device, dtype=torch.float32)
            out_r = dyn_logits_from_h_static(
                Wh0, h_static, ids_r_1d, w_tgt, w_np, reset_np, self.head_fisher, self.dyn_cfg,
                bij_lut=self._bij_lut,
            )
            if use_ptr:
                self._apply_pointer_1d(ids_r_1d, h_ptr_r, out_r)
            if use_rc:
                RH.apply_rendercopy_bonus(ids_r_list, self.tok, out_r, self.bonus)
            outs.append(out_r.view(1, T, V))
        return torch.cat(outs, dim=0)


class EnsembleM:
    """Strictly causal K-member probability-space ensemble + 5-view Gutter-Coalesced Pointer + RenderCopyV2 (`sr-24/exp02`)."""

    def __init__(
        self,
        models: list[MHGAUCED],
        tok,
        device,
        context: int,
        member_dyn_cfgs: list[dict],
        head_fishers: list,
        ens_cfg: dict | None = None,
        pointer=None,
    ):
        assert len(models) >= 1
        self.models = list(models)
        self.tok = tok
        self.device = device
        self.context = int(context)
        self._is_custom = isinstance(tok, CopyTikTok)
        self.ens_cfg = dict(ens_cfg) if ens_cfg else {}
        self.member_dyn_cfgs = [dict(d) if d else {"enabled": False, "lr_head": 0.0} for d in member_dyn_cfgs]
        self._members = [
            _M(m, tok, device, context, dyn_cfg=dc, head_fisher=hf, pointer=None)
            for m, dc, hf in zip(self.models, self.member_dyn_cfgs, head_fishers)
        ]
        use_bos_sink = bool(self.ens_cfg.get("use_bos_sink", True)) and self._is_custom
        cfg_bos = self.models[0].c.get("bos_id", None)
        self.bos_id = int(cfg_bos) if (use_bos_sink and cfg_bos is not None and int(cfg_bos) >= 0) else None
        self._tok_bos_id = int(cfg_bos) if (cfg_bos is not None and int(cfg_bos) >= 0) else -1
        self.eos_id = self._members[0].eos_id
        self.eot_id = self._members[0].eot_id
        self._tc_enter = self._members[0]._tc_enter
        self._tc_leave = self._members[0]._tc_leave
        self._role_tbl = self._members[0]._role_tbl
        self._bij_lut = self._members[0]._bij_lut
        self.pointer = pointer
        self.bonus = None
        if self.ens_cfg.get("bonus") and self._is_custom:
            self.bonus = RH.RenderCopyBonus().to(device).eval()
            self.bonus.load_state_dict(
                {k: torch.as_tensor(v, dtype=torch.float32, device=device) for k, v in self.ens_cfg["bonus"].items()}
            )
        K = len(self.models)
        w_raw = self.ens_cfg.get("weights", [1.0 / float(K)] * K)
        w_sum = max(1e-8, sum(float(x) for x in w_raw))
        self.weights = [float(x) / w_sum for x in w_raw]
        self.temps = [float(x) for x in self.ens_cfg.get("temps", [1.0] * K)]

    def tokenize(self, text: str):
        return self._members[0].tokenize(text)

    def token_offsets(self, text: str):
        return self._members[0].token_offsets(text)

    def detokenize(self, ids):
        return self._members[0].detokenize(ids)

    def _apply_pointer_1d(self, seq_1d: torch.Tensor, h_cat_1d: torch.Tensor, logits_2d: torch.Tensor):
        if self.pointer is None or self._tc_enter < 0 or self._tc_leave < 0:
            return
        all_ix = RH.tool_call_positions(
            seq_1d, self._tc_enter, self._tc_leave, self.eot_id, eos_id=self.eos_id
        )
        if all_ix.numel() == 0:
            return
        state = self.pointer.prepare(seq_1d, h_cat_1d, eos_id=self.eos_id, bos_id=self._tok_bos_id)
        for ix in all_ix.split(128):
            n = int(ix.numel())
            if n > 0:
                ix_pad = F.pad(ix, (0, 128 - n))
                lm_rows = logits_2d.index_select(0, ix_pad)
                m_rows = self.pointer(seq_1d, h_cat_1d, ix_pad, lm_rows, state)
                logits_2d[ix] = m_rows[:n].to(logits_2d.dtype)

    @torch.no_grad()
    def logits(self, ids):
        ids_cpu = ids if not ids.is_cuda else ids.cpu()
        ids = ids.to(self.device)
        B, T = ids.shape
        assert T <= self.context
        V = int(self.models[0].c["vocab"])
        use_ptr = (self.pointer is not None) and bool(self.ens_cfg.get("use_pointer", True))
        tot_hidden = sum(int(m.c["hidden"]) for m in self.models)
        ptr_dual = use_ptr and int(self.pointer.key.weight.shape[1]) == 2 * tot_hidden
        use_rc = (self.bonus is not None) and self._is_custom and bool(self.ens_cfg.get("use_rendercopy", True))

        outs = []
        Wh0_list = [m.lm_head.weight.detach().float() for m in self.models]
        for r in range(B):
            ids_r_2d = ids[r : r + 1]
            cu_r, _, pos_r, dk_r = doc_boundaries_and_pos(ids_r_2d, eos_id=self.eos_id)
            ids_r_1d = ids_r_2d.reshape(-1)
            lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
            sl_r = (~dk_r) | (ids_r_1d == self.eot_id) if self.eot_id >= 0 else (~dk_r)
            ids_r_list = ids_cpu[r].tolist()

            role_cache = {}
            acc_logp = None
            h_list = []

            for k_idx, (m_k, mem_k, dcfg_k, Wh0_k) in enumerate(
                zip(self.models, self._members, self.member_dyn_cfgs, Wh0_list)
            ):
                cos_r, sin_r = mem_k.compute_rope(ids_r_2d, pos_r)
                if ptr_dual:
                    h_k, h_mid_k = m_k.hidden(
                        ids_r_1d, cos_r, sin_r, dk_r, cu_r, max(1, T),
                        log_pos=lp_r, sink_local=sl_r, return_mid=True,
                    )
                    h_list.append(fuse_dual_depth_ptr_feat(h_k, h_mid_k))
                else:
                    h_k = m_k.hidden(
                        ids_r_1d, cos_r, sin_r, dk_r, cu_r, max(1, T), log_pos=lp_r, sink_local=sl_r
                    )
                    if use_ptr:
                        h_list.append(h_k)

                eta_sum = (
                    float(dcfg_k.get("eta_ultra", 0.0))
                    + float(dcfg_k.get("eta_fast", 0.0))
                    + float(dcfg_k.get("eta_slow", 0.0))
                    + float(dcfg_k.get("lr_head", 0.0))
                )
                do_dyn = (
                    bool(dcfg_k.get("enabled", False))
                    and eta_sum > 0.0
                    and T > int(dcfg_k.get("chunk", 128))
                )
                if do_dyn:
                    wt_id = round(float(dcfg_k.get("w_think_ident", 0.12)), 4)
                    if wt_id not in role_cache:
                        wnp, rnp = compute_causal_role_and_reset(
                            ids_r_list, self._role_tbl, w_think_ident=wt_id
                        )
                        wtgt = torch.from_numpy(wnp).to(device=self.device, dtype=torch.float32)
                        role_cache[wt_id] = (wnp, rnp, wtgt)
                    w_np, reset_np, w_tgt = role_cache[wt_id]
                    lg_k = dyn_logits_from_h_static(
                        Wh0_k, h_k, ids_r_1d, w_tgt, w_np, reset_np, mem_k.head_fisher, dcfg_k,
                        bij_lut=self._bij_lut,
                    )
                else:
                    W_dt = m_k.lm_head.weight.to(h_k.dtype)
                    lg_k = torch.empty((T, V), dtype=torch.float32, device=self.device)
                    for s in range(0, T, 4096):
                        lg_k[s : s + 4096] = (h_k[s : s + 4096] @ W_dt.t()).float()

                if len(self.models) == 1:
                    acc_logp = lg_k
                else:
                    acc_logp = _blend_member_logits_inplace(
                        acc_logp, lg_k, self.weights[k_idx], self.temps[k_idx]
                    )
                    if k_idx > 0:
                        del lg_k

            if use_ptr:
                h_cat = h_list[0] if len(h_list) == 1 else torch.cat(h_list, dim=-1)
                self._apply_pointer_1d(ids_r_1d, h_cat, acc_logp)
                del h_list, h_cat
            if use_rc:
                RH.apply_rendercopy_bonus(ids_r_list, self.tok, acc_logp, self.bonus)
            outs.append(acc_logp.view(1, T, V))
        return torch.cat(outs, dim=0)


def _load_pointer_from_sd(psd: dict, d_in: int, device) -> RH.MultiViewSessionPointer:
    coal_meta = None
    if "is_gutter" in psd and "indent_slot" in psd:
        coal_meta = {
            "is_gutter": psd["is_gutter"],
            "indent_slot": psd["indent_slot"],
            "coal_raw": psd["coal_raw"],
            "coal_esc": psd["coal_esc"],
        }
    kw = psd["key.weight"]
    d_qk_sd = int(kw.shape[0])
    d_in_sd = int(kw.shape[1])
    ptr = RH.MultiViewSessionPointer(
        d_in_sd, psd["canon"], psd["emissions"], coal_meta=coal_meta, d_qk=d_qk_sd
    ).to(device)
    ptr.load_state_dict(psd)
    ptr.eval()
    return ptr


def load(out_dir, device):
    cfg = json.load(open(os.path.join(out_dir, "config.json")))
    custom_path = os.path.join(out_dir, "custom_tok.json")
    if os.path.isfile(custom_path):
        tok = CopyTikTok.load(custom_path)
    else:
        from tokenizers import Tokenizer
        tok_path = resolve_tokenizer_path(os.path.join(out_dir, "tokenizer.json"), cfg.get("tokenizer_path", ""))
        tok = Tokenizer.from_file(tok_path)

    ens_members = cfg.get("ensemble_members", None)
    if ens_members and len(ens_members) >= 2:
        models = []
        dyn_cfgs = []
        fishers = []
        for idx_m, m_entry in enumerate(ens_members):
            m_cfg = m_entry["model"]
            m = MHGAUCED(m_cfg).to(device)
            sd_m = torch.load(os.path.join(out_dir, m_entry["weights_file"]), map_location=device)
            m.load_state_dict(sd_m)
            m.set_vocab_tables(tok)
            m.eval()
            models.append(m)
            dyn_cfgs.append(m_entry.get("dyn_eval", {"enabled": False, "lr_head": 0.0}))
            f_file = m_entry.get("fisher_file", "")
            f_path = os.path.join(out_dir, f_file) if f_file else ""
            fishers.append(torch.load(f_path, map_location=device) if (f_file and os.path.isfile(f_path)) else None)
        ptr = None
        ptr_path = os.path.join(out_dir, "pointer.pt")
        if os.path.isfile(ptr_path):
            psd = torch.load(ptr_path, map_location=device)
            tot_dim = sum(int(m.c["hidden"]) for m in models)
            ptr = _load_pointer_from_sd(psd, tot_dim, device)
        ens_cfg = cfg.get("ensemble", {})
        seq_len = int(models[0].c["seq_len"])
        return EnsembleM(models, tok, device, seq_len, dyn_cfgs, fishers, ens_cfg=ens_cfg, pointer=ptr)

    model = MHGAUCED(cfg["model"]).to(device)
    sd = torch.load(os.path.join(out_dir, "model.pt"), map_location=device)
    model.load_state_dict(sd)
    model.set_vocab_tables(tok)
    model.eval()
    dyn_cfg = cfg.get("dyn_eval", {"enabled": False, "lr_head": 0.0})
    fisher_path = os.path.join(out_dir, "head_fisher.pt")
    head_fisher = torch.load(fisher_path, map_location=device) if os.path.isfile(fisher_path) else None
    ptr = None
    ptr_path = os.path.join(out_dir, "pointer.pt")
    if os.path.isfile(ptr_path):
        psd = torch.load(ptr_path, map_location=device)
        ptr = _load_pointer_from_sd(psd, int(model.c["hidden"]), device)
    return _M(model, tok, device, cfg["model"]["seq_len"], dyn_cfg=dyn_cfg, head_fisher=head_fisher, pointer=ptr)


