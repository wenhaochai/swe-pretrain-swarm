"""Unlooped 24-Layer Holo-Inkling 2 Mini (D=1024, loop_num_passes=1, 16:16 MVA) + FA3-Sink + Holo-PPM*-32 + Raw DenseVE + Softcap.

Group A (`sr-16/exp10-a60m-inkling2-fa3-holo-mva`, `#1b98dbf`):
  Starts from the Inkling 2 Mini trunk (`/opt/start/arch/inkling_2_mini`, Apache-2.0) unlooped to 24 physical layers
  (`loop_num_passes=1`) at D=1024, I=2560, 16:16 Multi-Value Attention (MVA, `390.89M` params, `0.00%` Muon pad) with:
    - Native SM90 Hopper WGMMA `FA3-Sink` (`_FA3SinkVarlenAttn` exact `(out_tot, lse_tot)` per-token FP32 sink override),
    - Spill-free 3-pass SM90 `tl.associative_scan` `Holo-PPM*-32` + `1-Hop KeyShift` + `AtomBridge` + `LexSym` (`inkling_holo`),
    - Zero-Muon-pad 8-bank un-normed `DenseVE(x0)` (`holo_vsconv_mode="none_raw"`, `bypass_mode="none"`, `full_pos_mode="rope"`),
    - Boundary-Aligned 5:1 Full-32K placement (`full_attn_offset=3` at L3, L9, L15, L21) + `SublayerScale(2.0, 0.5)` + `SmearGate`,
    - `_PackedSoftcapSwiGLU` (`ckpt=0`) + `[0, 23]` asymmetric logit softcap + `ArgsOnly-LSE0` + exact `inv_temp` + `uncompiled_blocks()`.

Spec 8.2 interface: load(out_dir, device) -> M with tokenize / detokenize / token_offsets / bos_id / context / logits.
"""
import base64
import contextlib
import inspect
import json
import math
import os
import re
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import lexical as LEX
import inkling_attn_fused

try:
    import inkling_holo
except ImportError:
    inkling_holo = None

try:
    import triton  # noqa: F401
    import inkling_attnres
    _HAS_TRITON = True
except ImportError:
    inkling_attnres = None
    _HAS_TRITON = False

try:
    import inkling_static_sconv
except ImportError:
    inkling_static_sconv = None

try:
    import inkling_sconv as _INKLING_DYN_SCONV
except ImportError:
    _INKLING_DYN_SCONV = None

try:
    import inkling_split_band as _INKLING_SB
except ImportError:
    _INKLING_SB = None

BOS_ID, EOS_ID = 128000, 128001
SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"

# IsoHomoCopyTikTok regex (`cat -n` gutter absorption + RFC-8259 JSON escape isolation)
ISO_HOMO_COPY_BPE_PAT = (
    r'[\r\n]+ *\p{N}{1,6}\t|'
    r'(?:\\\\[nrt])+[\t ]*|(?:\\[nrt])+[\t ]*|'
    r' ?(?:\\\\["\'\\])+[^\s\\\p{L}\p{N}"]*| ?(?:\\["\'\\])+[^\s\\\p{L}\p{N}"]*|\\u[0-9a-fA-F]{4}|'
    r'(?:\'s|\'t|\'re|\'ve|\'m|\'ll|\'d)|'
    r'[^\r\n\t"\p{L}\p{N}\\]?\p{L}+|\p{N}{1,3}|'
    r' ?[^\s\\\p{L}\p{N}]+|\\+|[\r\n]+[\t ]*|\t+| +|\s+'
)
HOMO_COPY_BPE_PAT = ISO_HOMO_COPY_BPE_PAT
COPY_BPE_PAT = ISO_HOMO_COPY_BPE_PAT

DEFAULT_TOKENIZER_PATHS = (
    "/data/tokenizer/tokenizer.json",
    "/task/tokenizer/tokenizer.json",
)

CONFIG = dict(
    arch="inkling_2_mini",
    vocab=32768,
    bos_id=32757,
    eos_id=32758,
    eot_id=-1,
    hidden=1024,
    inter=2560,
    layers=16,
    heads=16,
    kv_heads=16,
    head_dim=64,
    rope_dim=32,
    rope_theta=1000000.0,
    rope_theta_local=10000.0,
    sliding_window_size=1024,
    d_rel=16,
    rel_extent=1024,
    log_scaling_n_floor=8192,
    log_scaling_alpha=0.1,
    qk_l2_clip_threshold=16.0,     # 2 * sqrt(head_dim=64)
    rel_l2_clip_threshold=8.0,     # 2 * sqrt(d_rel=16)
    sconv_kernel_size=4,
    sconv_init_std=0.02,
    n_layers_per_attn_res_block=4,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    loop_start=4,
    loop_end=12,
    loop_num_passes=1,
    loop_gate_rank=32,
    eps=1e-6,
    seq_len=32768,
    checkpoint_loop=False,
    packed_swiglu=True,
    full_attn_every=4,
    full_attn_offset=3,
    use_split_band=True,
    use_smear=True,
    indep_head=True,
    sublayer_scale=True,
    attn_out_scale_init=2.0,
    mlp_out_scale_init=0.5,
    emb_drop=0.0,
    head_bias_mode="fixed_lse0",
    use_logit_softcap=False,
    inv_temp=1.0,
    use_holo_mva=True,
    use_fa3_rope=False,
    use_sink_proj=True,
    use_lexsym_init=True,
    holo_ksconv_mode="none",       # "none" | "lo"
    holo_vsconv_mode="none_raw",   # "static_norm" | "static_raw" | "none_raw"
    full_pos_mode="rope",          # "rope" | "nope"
    bypass_mode="none",            # "isoctw" | "static" | "none"
    diag_beta_init=0.35,
    n_ve_banks=8,
    ve_gate_dim=32,
    ve_bias_init=-1.5,
    use_blexmixv=False,
    blex_mode="bound_off3",
    blex_every=3,
    blex_gate_dim=32,
    blex_gate_bias=-1.5,
)


# ==============================================================================
# Custom Lossless BPE Tokenizer (CopyTikTok + SystemBodyMacro) & Role Tables
# ==============================================================================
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
        system_bodies=None,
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
        ps = [None] * self.vocab_size
        char_len = [-1] * self.vocab_size
        for idx, b in enumerate(pb):
            try:
                s_piece = b.decode("utf-8")
                ps[idx] = s_piece
                char_len[idx] = len(s_piece)
            except UnicodeDecodeError:
                char_len[idx] = -1
        self.ps = ps
        self.char_len = char_len
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int64)

    def _split_system(self, text: str):
        bos = "<|begin_of_text|>"
        start = len(bos) if text.startswith(bos) else 0
        if self.system_bodies and text.startswith(SYSTEM_HEADER, start):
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
        return prefix + self._enc.encode(rest, allowed_special="all")

    def encode_to_numpy(self, text: str) -> np.ndarray:
        prefix, rest = self._split_system(text)
        if hasattr(self._enc, "encode_to_numpy"):
            tail = self._enc.encode_to_numpy(rest, allowed_special="all")
        else:
            tail = np.asarray(self._enc.encode(rest, allowed_special="all"), dtype=np.uint32)
        if not prefix:
            return tail
        out = np.empty(len(prefix) + len(tail), dtype=tail.dtype)
        out[:len(prefix)] = prefix
        out[len(prefix):] = tail
        return out

    def encode_batch(self, texts: list, num_threads: int = 4) -> list:
        if not texts:
            return []
        pref, rest = zip(*(self._split_system(text) for text in texts))
        tails = self._enc.encode_batch(list(rest), num_threads=max(1, int(num_threads)), allowed_special="all")
        return [p + t for p, t in zip(pref, tails)]

    def decode(self, ids) -> str:
        ps = self.ps
        try:
            return "".join(ps[int(i)] for i in ids)
        except TypeError:
            pb = self.pb
            return b"".join(pb[int(i)] for i in ids).decode("utf-8", errors="replace")

    def token_to_id(self, s: str):
        if s in self.special_tokens:
            return self.special_tokens[s]
        b = s.encode("utf-8")
        return self.mergeable_ranks.get(b)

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
    """Exact RFC-8259 (`json.dumps`) byte-level string escaping homomorphism (`\\`, `\"`, `\n`, `\r`, `\t`)."""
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
    """Constructs escape-conjugate and canonical surface tables over `CopyTikTok`."""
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


def build_vocab_role_tables(tok, vocab_size: int, bos_id, eos_id: int):
    """Precomputes token-byte metadata for the strictly causal left-to-right prefix turn scanner."""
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


def resolve_tokenizer_path(*extra_candidates) -> str:
    candidates = list(extra_candidates)
    env_tok = os.environ.get("NANOTB_TOKENIZER")
    if env_tok:
        candidates.append(env_tok)
    candidates.extend(DEFAULT_TOKENIZER_PATHS)
    for p in candidates:
        if not p:
            continue
        if p.endswith(".json"):
            if os.path.isfile(p):
                return p
            continue
        for sub in (os.path.join(p, "tokenizer", "tokenizer.json"), os.path.join(p, "tokenizer.json")):
            if os.path.isfile(sub):
                return sub
    raise FileNotFoundError(f"Could not find tokenizer.json in candidates: {candidates}")


# ==============================================================================
# Norms, Activations & Document Indexing (Inkling 2 Mini)
# ==============================================================================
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


def logit_softcap_23(raw_f: torch.Tensor) -> torch.Tensor:
    return 23.0 * torch.sigmoid((raw_f + 5.0) * (1.0 / 7.5))


def rope_tables(T: int, rope_dim: int, theta: float, device: torch.device):
    inv_freq = 1.0 / (float(theta) ** (torch.arange(0, rope_dim, 2, device=device, dtype=torch.float32) / float(rope_dim)))
    freqs = torch.outer(torch.arange(T, device=device, dtype=torch.float32), inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    xf = x.float()
    rot = torch.cat([-xf[..., d:], xf[..., :d]], dim=-1)
    return (xf * cos[:, None] + rot * sin[:, None]).to(x.dtype)


class _PackedSoftcapSwiGLU(torch.autograd.Function):
    """Packs `[wg; wu]` into one forward GEMM + bitwise-exact `ordered` recomputation backward (saves ~14 GiB HBM at 24L)."""

    @staticmethod
    def forward(ctx, h: torch.Tensor, wg: torch.Tensor, wu: torch.Tensor, gate_cap: float, up_cap: float):
        h_c = h.contiguous()
        I_dim = wg.shape[0]
        gu = F.linear(h_c, torch.cat((wg, wu), dim=0))
        gf = gu[:, :I_dim].float()
        uf = gu[:, I_dim:].float()
        gc, uc = float(gate_cap), float(up_cap)
        tg = (gf / gc).tanh()
        tu = (uf / uc).tanh()
        s = gf.sigmoid()
        act = ((tg * gc * s) * (tu * uc)).to(h_c.dtype)
        ctx.save_for_backward(h_c, wg, wu, gu)
        ctx.caps = (gc, uc)
        return act

    @staticmethod
    def backward(ctx, d_act: torch.Tensor):
        h_c, wg, wu, gu = ctx.saved_tensors
        gc, uc = ctx.caps
        I_dim = wg.shape[0]
        gf = gu[:, :I_dim].float()
        uf = gu[:, I_dim:].float()
        tg = (gf / gc).tanh()
        tu = (uf / uc).tanh()
        s = gf.sigmoid()
        d = d_act.float()
        gt = tg * gc
        dgs = d * (tu * uc)
        dup = d * (gt * s)
        cg = torch.addcmul(torch.ones_like(tg), tg, tg, value=-1.0)
        cu = torch.addcmul(torch.ones_like(tu), tu, tu, value=-1.0)
        dg = (((dgs * gt) * (1.0 - s)) * s + ((dgs * s) * gc * cg) / gc).to(h_c.dtype).contiguous()
        du = ((dup * uc * cu) / uc).to(h_c.dtype).contiguous()
        dh = (du @ wu) + (dg @ wg)
        dwg = dg.t() @ h_c
        dwu = du.t() @ h_c
        return dh, dwg, dwu, None, None


def doc_boundaries(ids_2d: torch.Tensor, eos_id: int = EOS_ID):
    """ids [B, T] -> cu_seqlens int32 over flattened B*T tokens (new doc at window start and after eos_id)."""
    B, T = ids_2d.shape
    N = B * T
    if N == 0:
        return torch.zeros(1, dtype=torch.int32, device=ids_2d.device), 0
    starts = torch.zeros(B, T, dtype=torch.bool, device=ids_2d.device)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    pos = torch.nonzero(starts.reshape(-1)).reshape(-1).to(torch.int32)
    cu = torch.cat([pos, torch.tensor([N], dtype=torch.int32, device=ids_2d.device)])
    max_len = int((cu[1:] - cu[:-1]).max())
    return cu, max_len


def doc_boundaries_and_pos(ids_2d: torch.Tensor, eos_id: int = EOS_ID):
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
    """Zero-GIL pure-NumPy causal document boundary builder bit-identical to `doc_boundaries`."""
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


def build_doc_meta(cu_seqlens: torch.Tensor, n_tokens: int, n_floor: int, alpha: float):
    """Precompute per-token document bounds, log-position scale, and 3-lag same-document masks without host sync."""
    device = cu_seqlens.device
    idx = torch.arange(n_tokens, device=device, dtype=torch.int32)
    seg = torch.searchsorted(cu_seqlens[1:], idx, right=True)
    doc_start = cu_seqlens[seg]
    doc_end = cu_seqlens[seg + 1]
    doc_pos = idx - doc_start
    log_scale = 1.0 + alpha * torch.log(((doc_pos + 1).float() / float(n_floor)).clamp(min=1.0))
    same1 = (seg[1:] == seg[:-1]).float().unsqueeze(-1) if n_tokens > 1 else idx.new_zeros((0, 1), dtype=torch.float32)
    same2 = (seg[2:] == seg[:-2]).float().unsqueeze(-1) if n_tokens > 2 else idx.new_zeros((0, 1), dtype=torch.float32)
    same3 = (seg[3:] == seg[:-3]).float().unsqueeze(-1) if n_tokens > 3 else idx.new_zeros((0, 1), dtype=torch.float32)
    return doc_start, doc_end, log_scale, same1, same2, same3


def build_doc_meta_holo(cu_seqlens: torch.Tensor, n_tokens: int, n_floor: int, alpha: float):
    """Precompute document bounds, doc_pos, doc_keep, log_pos, log_scale, and 3-lag same-doc masks."""
    device = cu_seqlens.device
    idx = torch.arange(n_tokens, device=device, dtype=torch.int32)
    seg = torch.searchsorted(cu_seqlens[1:], idx, right=True)
    doc_start = cu_seqlens[seg].contiguous()
    doc_end = cu_seqlens[seg + 1].contiguous()
    doc_pos = idx - doc_start
    doc_pos_f = doc_pos.float()
    log_scale = 1.0 + alpha * torch.log(((doc_pos_f + 1.0) / float(n_floor)).clamp(min=1.0))
    doc_keep = doc_pos > 0
    log_pos = torch.log1p(doc_pos_f)
    same1 = (seg[1:] == seg[:-1]).float().unsqueeze(-1) if n_tokens > 1 else idx.new_zeros((0, 1), dtype=torch.float32)
    same2 = (seg[2:] == seg[:-2]).float().unsqueeze(-1) if n_tokens > 2 else idx.new_zeros((0, 1), dtype=torch.float32)
    same3 = (seg[3:] == seg[:-3]).float().unsqueeze(-1) if n_tokens > 3 else idx.new_zeros((0, 1), dtype=torch.float32)
    return doc_start, doc_end, doc_pos, log_scale, same1, same2, same3, doc_keep, log_pos


# ==============================================================================
# Causal Short Convolutions (k = 4, <eos>-isolated) & Attention Reference
# ==============================================================================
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


_static_sconv_ref = static_sconv
if inkling_static_sconv is not None:
    static_sconv = inkling_static_sconv.static_sconv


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
    xf = x.float()
    dt = torch.bfloat16 if dyn_in.is_cuda else dyn_in.dtype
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


_InklingTritonAttn = inkling_attn_fused.InklingAttnFused
if _INKLING_DYN_SCONV is not None:
    dynamic_sconv = _INKLING_DYN_SCONV.dynamic_sconv


# ==============================================================================
# Zero-Kernel-Change Native SM90 FlashAttention-3 + Per-Token LSE Sink Override
# ==============================================================================
def sink_attn_exact_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: torch.Tensor,
    cu_seqlens: torch.Tensor,
    is_sliding: bool,
    window: int,
) -> torch.Tensor:
    """Exact differentiable FP32 reference for causal / sliding varlen GQA/MVA with optional per-token sinks."""
    N, H, hd = q.shape
    if N == 0:
        return q.new_empty((0, H, hd))
    KV = k.shape[1]
    rep = H // KV
    scale = 1.0 / math.sqrt(float(hd))
    outs = []
    cu = cu_seqlens.tolist()
    for i in range(len(cu) - 1):
        s, e = cu[i], cu[i + 1]
        L = e - s
        if L <= 0:
            continue
        qi = q[s:e].float().permute(1, 0, 2)
        ki = (k[s:e].float().repeat_interleave(rep, dim=1) if rep > 1 else k[s:e].float()).permute(1, 0, 2)
        vi = (v[s:e].float().repeat_interleave(rep, dim=1) if rep > 1 else v[s:e].float()).permute(1, 0, 2)
        scores = torch.matmul(qi, ki.transpose(-1, -2)) * scale
        idx = torch.arange(L, device=q.device)
        dist = idx[:, None] - idx[None, :]
        valid = dist >= 0
        if is_sliding and window > 0:
            valid = valid & (dist < window)
        scores = scores.masked_fill(~valid.unsqueeze(0), float("-inf"))
        lse_0 = torch.logsumexp(scores, dim=-1)
        p_0 = torch.exp(scores - lse_0.unsqueeze(-1))
        o_0 = torch.matmul(p_0, vi)
        if sinks is not None:
            sk = sinks[s:e].float().permute(1, 0)
            lse_tot = torch.logaddexp(lse_0, sk)
            o = (torch.exp(lse_0 - lse_tot).unsqueeze(-1) * o_0).permute(1, 0, 2).to(q.dtype)
        else:
            o = o_0.permute(1, 0, 2).to(q.dtype)
        outs.append(o)
    return torch.cat(outs, dim=0) if outs else q.new_empty((0, H, hd))


class _FA2SinkVarlenAttn(torch.autograd.Function):
    """Exact CUDA FlashAttention varlen + `(out_tot, lse_tot)` per-token LSE sink override via `aten._flash_attention`."""

    @staticmethod
    def forward(ctx, q, k, v, sinks, cu_seqlens, max_seqlen: int, is_sliding: bool, window: int):
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        has_sink = sinks is not None
        sinks_f = sinks.float().contiguous() if has_sink else q.new_empty((0,), dtype=torch.float32)
        sm_scale = 1.0 / math.sqrt(float(q.shape[-1]))
        wl = int(window - 1) if (is_sliding and window > 0) else None
        wr = 0 if (is_sliding and window > 0) else None

        out_fa, lse_fa, rng_state, unused, _ = torch.ops.aten._flash_attention_forward(
            q, k, v, cu_seqlens, cu_seqlens, int(max_seqlen), int(max_seqlen),
            0.0, True, False, scale=sm_scale, window_size_left=wl, window_size_right=wr,
        )
        if has_sink:
            lse_0 = lse_fa.transpose(0, 1)
            lse_tot = torch.logaddexp(lse_0, sinks_f)
            alpha = torch.exp(lse_0 - lse_tot).unsqueeze(-1)
            out_tot = (out_fa.float() * alpha).to(q.dtype).contiguous()
        else:
            out_tot = out_fa.contiguous()
            lse_tot = lse_fa.transpose(0, 1).contiguous()

        ctx.save_for_backward(q, k, v, sinks_f, out_tot, lse_tot, cu_seqlens, rng_state, unused)
        ctx.meta = (int(max_seqlen), wl, wr, sm_scale, sinks.dtype if has_sink else torch.float32, has_sink)
        return out_tot

    @staticmethod
    def backward(ctx, dout):
        q, k, v, sinks_f, out_tot, lse_tot, cu_seqlens, rng_state, unused = ctx.saved_tensors
        max_seqlen, wl, wr, sm_scale, s_dtype, has_sink = ctx.meta
        do = dout.to(q.dtype).contiguous()
        if has_sink:
            delta = (do.float() * out_tot.float()).sum(-1)
            dsinks = (-torch.exp(sinks_f - lse_tot) * delta).to(s_dtype)
        else:
            dsinks = None
        lse_tot_fa = lse_tot.transpose(0, 1).contiguous()
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        torch.ops.aten._flash_attention_backward(
            do, q, k, v, out_tot, lse_tot_fa, dq, dk, dv,
            cu_seqlens, cu_seqlens, max_seqlen, max_seqlen,
            0.0, True, rng_state, unused, None,
            scale=sm_scale, window_size_left=wl, window_size_right=wr,
        )
        return dq, dk, dv, dsinks, None, None, None, None


class _CPUSinkFullAttn(torch.autograd.Function):
    """Exact CPU FlashAttention + `(out_tot, lse_tot)` per-token sink override."""

    @staticmethod
    def forward(ctx, q, k, v, sinks, cu_seqlens):
        N, H, hd = q.shape
        KV = k.shape[1]
        rep = H // KV
        sm_scale = 1.0 / math.sqrt(float(hd))
        q_f = q.float().contiguous()
        k_f = k.float().contiguous()
        v_f = v.float().contiguous()
        has_sink = sinks is not None
        sinks_f = sinks.float().contiguous() if has_sink else q.new_empty((0,), dtype=torch.float32)
        out_tot = torch.empty((N, H, hd), dtype=torch.float32, device=q.device)
        lse_tot = torch.empty((N, H), dtype=torch.float32, device=q.device)
        cu = cu_seqlens.tolist()
        for i in range(len(cu) - 1):
            a, b = cu[i], cu[i + 1]
            M = b - a
            if M <= 0:
                continue
            ke = k_f[a:b].repeat_interleave(rep, dim=1) if rep > 1 else k_f[a:b]
            ve = v_f[a:b].repeat_interleave(rep, dim=1) if rep > 1 else v_f[a:b]
            q4 = q_f[a:b].permute(1, 0, 2).unsqueeze(0).contiguous()
            k4 = ke.permute(1, 0, 2).unsqueeze(0).contiguous()
            v4 = ve.permute(1, 0, 2).unsqueeze(0).contiguous()
            o4, l3 = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu(
                q4, k4, v4, 0.0, True, scale=sm_scale
            )
            o_doc = o4.squeeze(0).permute(1, 0, 2)
            l_doc = l3.squeeze(0).transpose(0, 1)
            if has_sink:
                lt = torch.logaddexp(l_doc, sinks_f[a:b])
                out_tot[a:b] = torch.exp(l_doc - lt).unsqueeze(-1) * o_doc
                lse_tot[a:b] = lt
            else:
                out_tot[a:b] = o_doc
                lse_tot[a:b] = l_doc
        ctx.save_for_backward(q_f, k_f, v_f, sinks_f, out_tot, lse_tot, cu_seqlens)
        ctx.dtypes = (q.dtype, k.dtype, v.dtype, sinks.dtype if has_sink else torch.float32, sm_scale, has_sink)
        return out_tot.to(q.dtype)

    @staticmethod
    def backward(ctx, dout):
        q_f, k_f, v_f, sinks_f, out_tot, lse_tot, cu_seqlens = ctx.saved_tensors
        q_dt, k_dt, v_dt, s_dt, sm_scale, has_sink = ctx.dtypes
        N, H, hd = q_f.shape
        KV = k_f.shape[1]
        rep = H // KV
        do_f = dout.float().contiguous()
        if has_sink:
            delta = (do_f * out_tot).sum(-1)
            dsinks = (-torch.exp(sinks_f - lse_tot) * delta).to(s_dt)
        else:
            dsinks = None
        dq = torch.empty_like(q_f)
        dk = torch.empty_like(k_f)
        dv = torch.empty_like(v_f)
        cu = cu_seqlens.tolist()
        for i in range(len(cu) - 1):
            a, b = cu[i], cu[i + 1]
            M = b - a
            if M <= 0:
                continue
            ke = k_f[a:b].repeat_interleave(rep, dim=1) if rep > 1 else k_f[a:b]
            ve = v_f[a:b].repeat_interleave(rep, dim=1) if rep > 1 else v_f[a:b]
            do4 = do_f[a:b].permute(1, 0, 2).unsqueeze(0).contiguous()
            q4 = q_f[a:b].permute(1, 0, 2).unsqueeze(0).contiguous()
            k4 = ke.permute(1, 0, 2).unsqueeze(0).contiguous()
            v4 = ve.permute(1, 0, 2).unsqueeze(0).contiguous()
            o4 = out_tot[a:b].permute(1, 0, 2).unsqueeze(0).contiguous()
            l3 = lse_tot[a:b].unsqueeze(0).transpose(1, 2).contiguous()
            dq4, dk4, dv4 = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu_backward(
                do4, q4, k4, v4, o4, l3, 0.0, True, scale=sm_scale
            )
            dq[a:b] = dq4.squeeze(0).permute(1, 0, 2)
            dke = dk4.squeeze(0).permute(1, 0, 2)
            dve = dv4.squeeze(0).permute(1, 0, 2)
            if rep > 1:
                dk[a:b] = dke.view(M, KV, rep, hd).sum(2)
                dv[a:b] = dve.view(M, KV, rep, hd).sum(2)
            else:
                dk[a:b] = dke
                dv[a:b] = dve
        return dq.to(q_dt), dk.to(k_dt), dv.to(v_dt), dsinks, None


_FA3_SINK_CAPS = {}


def _build_fa3_callables(mod):
    if not (hasattr(mod, "_flash_attn_forward") and hasattr(mod, "_flash_attn_backward")):
        return None
    fwd_fn_raw = mod._flash_attn_forward
    bwd_fn_raw = mod._flash_attn_backward
    fwd_params = list(inspect.signature(fwd_fn_raw).parameters.values())
    bwd_params = list(inspect.signature(bwd_fn_raw).parameters.values())

    def _run_fwd(q, k, v, cu_seqlens, max_seqlen: int, sm_scale: float, is_sliding: bool, window: int):
        ws_l = int(window - 1) if (is_sliding and window > 0) else -1
        ws_r = 0 if (is_sliding and window > 0) else -1
        val_map = {
            "q": q,
            "k": k,
            "v": v,
            "cu_seqlens_q": cu_seqlens,
            "cu_seqlens_k": cu_seqlens,
            "max_seqlen_q": int(max_seqlen),
            "max_seqlen_k": int(max_seqlen),
            "softmax_scale": float(sm_scale),
            "causal": True,
            "window_size": (ws_l, ws_r),
            "window_size_left": ws_l,
            "window_size_right": ws_r,
            "softcap": 0.0,
            "pack_gqa": None,
            "sm_margin": 0,
        }
        kwargs = {}
        for p in fwd_params:
            if p.name in val_map:
                kwargs[p.name] = val_map[p.name]
            elif p.default is inspect.Parameter.empty:
                kwargs[p.name] = None
        res = fwd_fn_raw(**kwargs)
        return res[0], res[1]

    def _run_bwd(do, q, k, v, out_tot, lse_tot_fa, cu_seqlens, max_seqlen: int, sm_scale: float, is_sliding: bool, window: int):
        ws_l = int(window - 1) if (is_sliding and window > 0) else -1
        ws_r = 0 if (is_sliding and window > 0) else -1
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        val_map = {
            "dout": do,
            "q": q,
            "k": k,
            "v": v,
            "out": out_tot,
            "softmax_lse": lse_tot_fa,
            "cu_seqlens_q": cu_seqlens,
            "cu_seqlens_k": cu_seqlens,
            "max_seqlen_q": int(max_seqlen),
            "max_seqlen_k": int(max_seqlen),
            "dq": dq,
            "dk": dk,
            "dv": dv,
            "softmax_scale": float(sm_scale),
            "causal": True,
            "window_size": (ws_l, ws_r),
            "window_size_left": ws_l,
            "window_size_right": ws_r,
            "softcap": 0.0,
            "deterministic": False,
            "sm_margin": 0,
        }
        kwargs = {}
        for p in bwd_params:
            if p.name in val_map:
                kwargs[p.name] = val_map[p.name]
            elif p.default is inspect.Parameter.empty:
                kwargs[p.name] = None
        bwd_fn_raw(**kwargs)
        return dq, dk, dv

    return _run_fwd, _run_bwd


class _FA3SinkVarlenAttn(torch.autograd.Function):
    """Native SM90 Hopper WGMMA FlashAttention-3 varlen + exact `(out_tot, lse_tot)` per-token sink override."""

    @staticmethod
    def forward(ctx, q, k, v, sinks, cu_seqlens, max_seqlen: int, is_sliding: bool, window: int, fwd_fn, bwd_fn, lse_transposed: bool):
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        has_sink = sinks is not None
        sinks_f = sinks.float().contiguous() if has_sink else q.new_empty((0,), dtype=torch.float32)
        sm_scale = 1.0 / math.sqrt(float(q.shape[-1]))
        out_fa, lse_fa = fwd_fn(q, k, v, cu_seqlens, int(max_seqlen), sm_scale, bool(is_sliding), int(window))
        lse_0 = (lse_fa.transpose(0, 1) if lse_transposed else lse_fa).float()
        if has_sink:
            lse_tot = torch.logaddexp(lse_0, sinks_f)
            alpha = torch.exp(lse_0 - lse_tot).unsqueeze(-1)
            out_tot = (out_fa.float() * alpha).to(q.dtype).contiguous()
        else:
            lse_tot = lse_0.contiguous()
            out_tot = out_fa.contiguous()
        ctx.save_for_backward(q, k, v, sinks_f, out_tot, lse_tot, cu_seqlens)
        ctx.meta = (int(max_seqlen), bool(is_sliding), int(window), sm_scale, sinks.dtype if has_sink else torch.float32, bwd_fn, lse_transposed, has_sink)
        return out_tot

    @staticmethod
    def backward(ctx, dout):
        q, k, v, sinks_f, out_tot, lse_tot, cu_seqlens = ctx.saved_tensors
        max_seqlen, is_sliding, window, sm_scale, s_dtype, bwd_fn, lse_transposed, has_sink = ctx.meta
        do = dout.to(q.dtype).contiguous()
        if has_sink:
            delta = (do.float() * out_tot.float()).sum(-1)
            dsinks = (-torch.exp(sinks_f - lse_tot) * delta).to(s_dtype)
        else:
            dsinks = None
        lse_tot_fa = lse_tot.transpose(0, 1).contiguous() if lse_transposed else lse_tot.contiguous()
        dq, dk, dv = bwd_fn(do, q, k, v, out_tot, lse_tot_fa, cu_seqlens, max_seqlen, sm_scale, is_sliding, window)
        return dq, dk, dv, dsinks, None, None, None, None, None, None, None


def get_fa3_sink_caps(H: int, KV: int, hd: int):
    dev_idx = torch.cuda.current_device() if torch.cuda.is_available() else -1
    key = (dev_idx, int(H), int(KV), int(hd))
    if key in _FA3_SINK_CAPS:
        return _FA3_SINK_CAPS[key]
    if not torch.cuda.is_available():
        _FA3_SINK_CAPS[key] = (None, None, False, False, True)
        return _FA3_SINK_CAPS[key]
    try:
        major, _ = torch.cuda.get_device_capability()
        if major != 9:
            _FA3_SINK_CAPS[key] = (None, None, False, False, True)
            return _FA3_SINK_CAPS[key]
        mod = None
        try:
            import flash_attn_interface as _fai
            mod = _fai
        except Exception:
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
        pair = _build_fa3_callables(mod)
        if pair is None:
            _FA3_SINK_CAPS[key] = (None, None, False, False, True)
            return _FA3_SINK_CAPS[key]
        fwd_fn, bwd_fn = pair
        dev = torch.device("cuda", dev_idx)
        g = torch.Generator(device=dev).manual_seed(20261202)
        qp = torch.randn(96, H, hd, device=dev, dtype=torch.bfloat16, generator=g)
        kp = torch.randn(96, KV, hd, device=dev, dtype=torch.bfloat16, generator=g)
        vp = torch.randn(96, KV, hd, device=dev, dtype=torch.bfloat16, generator=g)
        sp = torch.randn(96, H, device=dev, dtype=torch.float32, generator=g) * 1.5
        dop = torch.randn(96, H, hd, device=dev, dtype=torch.bfloat16, generator=g)
        cu = torch.tensor([0, 40, 96], device=dev, dtype=torch.int32)
        _, lse_probe = fwd_fn(qp, kp, vp, cu, 56, 1.0 / math.sqrt(float(hd)), False, -1)
        lse_transposed = (lse_probe.shape[0] == H and lse_probe.shape[1] == 96)

        glob_ok, win_ok = False, False
        with torch.enable_grad():
            for is_sl, win in ((False, -1), (True, 24)):
                try:
                    q1 = qp.detach().clone().requires_grad_(True)
                    k1 = kp.detach().clone().requires_grad_(True)
                    v1 = vp.detach().clone().requires_grad_(True)
                    s1 = sp.detach().clone().requires_grad_(True)
                    o1 = sink_attn_exact_ref(q1, k1, v1, s1, cu, is_sl, win)
                    dq1, dk1, dv1, ds1 = torch.autograd.grad(o1, (q1, k1, v1, s1), grad_outputs=dop)

                    q2 = qp.detach().clone().requires_grad_(True)
                    k2 = kp.detach().clone().requires_grad_(True)
                    v2 = vp.detach().clone().requires_grad_(True)
                    s2 = sp.detach().clone().requires_grad_(True)
                    o2 = _FA3SinkVarlenAttn.apply(q2, k2, v2, s2, cu, 56, is_sl, win, fwd_fn, bwd_fn, lse_transposed)
                    dq2, dk2, dv2, ds2 = torch.autograd.grad(o2, (q2, k2, v2, s2), grad_outputs=dop)

                    err = max(
                        float((o1.float() - o2.float()).abs().max().item()),
                        float((dq1.float() - dq2.float()).abs().max().item()),
                        float((dk1.float() - dk2.float()).abs().max().item()),
                        float((dv1.float() - dv2.float()).abs().max().item()),
                        float((ds1.float() - ds2.float()).abs().max().item()),
                    )
                    if err <= 2.0e-2:
                        if is_sl:
                            win_ok = True
                        else:
                            glob_ok = True
                except Exception:
                    pass
        _FA3_SINK_CAPS[key] = (fwd_fn if (glob_ok or win_ok) else None, bwd_fn, glob_ok, win_ok, lse_transposed)
    except Exception:
        _FA3_SINK_CAPS[key] = (None, None, False, False, True)
    return _FA3_SINK_CAPS[key]


def flash_sink_varlen_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    is_sliding: bool,
    window: int,
) -> torch.Tensor:
    """Dispatch `FA3-Sink` (SM90 WGMMA) -> `FA2-Sink` (`aten._flash_attention`) -> `CPU-Sink`."""
    if q.shape[0] == 0:
        return q.new_empty((0, q.shape[1], v.shape[2]))
    if q.is_cuda and q.dtype in (torch.bfloat16, torch.float16):
        fwd_fn, bwd_fn, glob_ok, win_ok, lse_tr = get_fa3_sink_caps(q.shape[1], k.shape[1], q.shape[2])
        if fwd_fn is not None and ((is_sliding and win_ok) or ((not is_sliding) and glob_ok)):
            return _FA3SinkVarlenAttn.apply(
                q, k, v, sinks, cu_seqlens, int(max_seqlen), bool(is_sliding), int(window), fwd_fn, bwd_fn, lse_tr
            )
        return _FA2SinkVarlenAttn.apply(q, k, v, sinks, cu_seqlens, int(max_seqlen), bool(is_sliding), int(window))
    if (not q.is_cuda) and (not is_sliding):
        return _CPUSinkFullAttn.apply(q, k, v, sinks, cu_seqlens)
    return sink_attn_exact_ref(q, k, v, sinks, cu_seqlens, bool(is_sliding), int(window))


# ==============================================================================
# Block Attention Residuals, Cross-Pass Message Gates & Inkling2Mini Trunk
# ==============================================================================
def _block_attn_res_impl(normed_blocks: list, partial: torch.Tensor, query: torch.Tensor, eps: float):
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


def message_attn_res_all(prev_normed_blocks: list, prev_hidden: torch.Tensor, queries: torch.Tensor, eps: float):
    p_norm = unweighted_rms_norm_f32(prev_hidden, eps)
    states = [*prev_normed_blocks, p_norm]
    D = p_norm.shape[-1]
    L_loop, Q_num, _ = queries.shape
    qf = queries.float().reshape(L_loop * Q_num, D) * (D ** -0.5)
    scores = torch.stack([F.linear(s.float(), qf) for s in states], dim=-1)
    probs = F.softmax(scores, dim=-1)
    out = probs[:, :, 0:1] * states[0].float().unsqueeze(1)
    for k in range(1, len(states)):
        out.add_(probs[:, :, k:k + 1] * states[k].float().unsqueeze(1))
    out_dt = torch.bfloat16 if prev_hidden.is_cuda else torch.float32
    return out.to(out_dt).permute(1, 0, 2).reshape(L_loop, Q_num, -1, D)


def _msg_gate_fn(
    h: torch.Tensor,
    m: torch.Tensor,
    w_down: torch.Tensor,
    w_forget: torch.Tensor,
    w_msg: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    hf, mf = h.float(), m.float()
    dt = torch.bfloat16 if h.is_cuda else torch.float32
    nh = F.rms_norm(hf, (hf.shape[-1],), eps=eps).to(dt)
    nm = F.rms_norm(mf, (mf.shape[-1],), eps=eps).to(dt)
    g = F.linear(torch.cat([nh, nm], dim=-1), w_down.to(dt)).float()
    fg = torch.tanh(F.linear(g, w_forget.float()))
    mg = torch.tanh(F.linear(g, w_msg.float()))
    return (1.0 - fg) * hf + mg * mf


_BLOCK_AR = inkling_attnres.block_attn_res if inkling_attnres is not None else _block_attn_res_impl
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
    x0: torch.Tensor = None,
    wve: torch.Tensor = None,
    ve_gate_1d: torch.Tensor = None,
    ve_bias_1d: torch.Tensor = None,
    blex_gd: int = 32,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    q_raw = F.linear(q_in, wq.to(dt)).view(N, H, hd)
    q = scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip)

    k_raw = F.linear(k_in, wk.to(dt))
    k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    if wve is not None and x0 is not None:
        v_raw_3d = F.linear(v_in, wv.to(dt)).view(N, KV, hd)
        ve = F.linear(x0, wve.to(dt)).view(N, KV, hd)
        sig = torch.sigmoid(
            F.linear(v_in[:, :blex_gd].float(), ve_gate_1d.view(KV, blex_gd).float(), ve_bias_1d.float())
        )
        v_raw = (
            (2.0 * (1.0 - sig)).to(dt).unsqueeze(-1) * v_raw_3d
            + (2.0 * sig).to(dt).unsqueeze(-1) * ve
        ).reshape(N, KV * hd)
    else:
        v_raw = F.linear(v_in, wv.to(dt))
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
    x0: torch.Tensor = None,
    wve: torch.Tensor = None,
    ve_gate_1d: torch.Tensor = None,
    ve_bias_1d: torch.Tensor = None,
    blex_gd: int = 32,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    ls = log_scale[:, None, None]
    q_raw = F.linear(q_in, wq.to(dt)).view(N, H, hd)
    q = (scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip).float() * ls).to(dt)

    k_raw = F.linear(k_in, wk.to(dt))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    if wve is not None and x0 is not None:
        v_raw_3d = F.linear(v_in, wv.to(dt)).view(N, KV, hd)
        ve = F.linear(x0, wve.to(dt)).view(N, KV, hd)
        sig = torch.sigmoid(
            F.linear(v_in[:, :blex_gd].float(), ve_gate_1d.view(KV, blex_gd).float(), ve_bias_1d.float())
        )
        v_raw = (
            (2.0 * (1.0 - sig)).to(dt).unsqueeze(-1) * v_raw_3d
            + (2.0 * sig).to(dt).unsqueeze(-1) * ve
        ).reshape(N, KV * hd)
    else:
        v_raw = F.linear(v_in, wv.to(dt))
    v_conv = dynamic_sconv(v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(dt)

    sinks = F.linear(q_in, wsink.to(dt)).float()
    rel_raw = F.linear(q_in, wrel.to(dt)).view(N, H, d_rel)
    rel_states = (scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip).float() * ls).to(dt)
    return q, k, v, rel_states, sinks


def _holo_mix_v(
    v_in: torch.Tensor,
    v_raw_3d: torch.Tensor,
    ve_bank: torch.Tensor,
    ve_gw_3d: torch.Tensor,
    ve_gb_1d: torch.Tensor,
    v_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    vsconv_mode: str,
    eps: float,
) -> torch.Tensor:
    N, KV, hd = v_raw_3d.shape
    dt = v_in.dtype
    if ve_bank is not None and ve_gw_3d is not None:
        gd = ve_gw_3d.shape[-1]
        sig = torch.sigmoid(
            F.linear(v_in[:, :gd].float(), ve_gw_3d.view(KV, gd).float(), ve_gb_1d.float())
        ).unsqueeze(-1)
        v_mix_3d = (2.0 * (1.0 - sig) * v_raw_3d.float() + 2.0 * sig * ve_bank.float()).to(dt)
    else:
        v_mix_3d = v_raw_3d
    if vsconv_mode == "none_raw":
        return v_mix_3d
    v_conv = static_sconv(v_mix_3d.reshape(N, KV * hd), v_sconv_w, same1, same2, same3).view(N, KV, hd)
    if vsconv_mode == "static_raw":
        return v_conv
    return unweighted_rms_norm_f32(v_conv, eps).to(dt)


def _holo_sliding_pre(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    wq: torch.Tensor,
    q_scale: torch.Tensor,
    wk: torch.Tensor,
    k_scale: torch.Tensor,
    k_sconv_lo: torch.Tensor,
    wv: torch.Tensor,
    v_sconv_w: torch.Tensor,
    wsink: torch.Tensor,
    ve_bank: torch.Tensor,
    ve_gw_3d: torch.Tensor,
    ve_gb_1d: torch.Tensor,
    atom_q: torch.Tensor,
    atom_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    vsconv_mode: str,
    eps: float,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    q_sz = H // 4
    q_raw = F.linear(q_in, wq.to(dt)).view(N, H, hd)
    k_raw = F.linear(k_in, wk.to(dt)).view(N, KV, hd)
    v_raw = F.linear(v_in, wv.to(dt)).view(N, KV, hd)

    if k_sconv_lo is not None:
        k_lo_conv = static_sconv(k_raw[:, :, :32].reshape(N, KV * 32), k_sconv_lo, same1, same2, same3).view(N, KV, 32)
        k_raw = torch.cat([k_lo_conv, k_raw[:, :, 32:]], dim=-1)

    qf = unweighted_rms_norm_f32(q_raw, eps) * q_scale.view(1, H, hd).float()
    kf = unweighted_rms_norm_f32(k_raw, eps) * k_scale.view(1, KV, hd).float()
    q_lo = apply_rope(qf[:, :, :32], cos, sin).float()
    k_lo = apply_rope(kf[:, :, :32], cos, sin).float()
    q_hi = qf[:, :, 32:]
    k_hi = kf[:, :, 32:]

    if ve_bank is not None:
        ve_h = ve_bank.float()
        ve_atom = ve_h[:, q_sz:, :32] + ve_h[:, q_sz:, 32:]
        q_hi = torch.cat(
            [q_hi[:, :q_sz, :], q_hi[:, q_sz:, :] + atom_q[q_sz:].view(1, H - q_sz, 1).float() * ve_atom],
            dim=1,
        )
        k_hi = torch.cat(
            [k_hi[:, :q_sz, :], k_hi[:, q_sz:, :] + atom_k[q_sz:].view(1, KV - q_sz, 1).float() * ve_atom],
            dim=1,
        )

    v = _holo_mix_v(v_in, v_raw, ve_bank, ve_gw_3d, ve_gb_1d, v_sconv_w, same1, same2, same3, vsconv_mode, eps)
    sinks = F.linear(q_in.float(), wsink.float()) if wsink is not None else None
    q_pre = torch.cat([q_lo, q_hi], dim=-1).to(dt)
    k_pre = torch.cat([k_lo, k_hi], dim=-1).to(dt)
    return q_pre, k_pre, v, sinks


def _holo_full_pre(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    wq: torch.Tensor,
    q_scale: torch.Tensor,
    wk: torch.Tensor,
    k_scale: torch.Tensor,
    k_sconv_lo: torch.Tensor,
    wv: torch.Tensor,
    v_sconv_w: torch.Tensor,
    wsink: torch.Tensor,
    ve_bank: torch.Tensor,
    ve_gw_3d: torch.Tensor,
    ve_gb_1d: torch.Tensor,
    atom_q: torch.Tensor,
    atom_k: torch.Tensor,
    ss_gain: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    log_scale: torch.Tensor,
    log_pos: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    full_pos_mode: str,
    vsconv_mode: str,
    eps: float,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    q_sz = H // 4
    q_raw = F.linear(q_in, wq.to(dt)).view(N, H, hd)
    k_raw = F.linear(k_in, wk.to(dt)).view(N, KV, hd)
    v_raw = F.linear(v_in, wv.to(dt)).view(N, KV, hd)

    if k_sconv_lo is not None:
        k_lo_conv = static_sconv(k_raw[:, :, :32].reshape(N, KV * 32), k_sconv_lo, same1, same2, same3).view(N, KV, 32)
        k_raw = torch.cat([k_lo_conv, k_raw[:, :, 32:]], dim=-1)

    qf = unweighted_rms_norm_f32(q_raw, eps) * q_scale.view(1, H, hd).float()
    kf = unweighted_rms_norm_f32(k_raw, eps) * k_scale.view(1, KV, hd).float()
    q_scale_m = (1.0 + log_pos[:, None, None] * ss_gain.view(1, H, 1).float()) * log_scale[:, None, None]
    if full_pos_mode == "nope":
        q_lo = qf[:, :, :32] * q_scale_m
        k_lo = kf[:, :, :32]
    else:
        q_lo = apply_rope(qf[:, :, :32], cos, sin).float() * q_scale_m
        k_lo = apply_rope(kf[:, :, :32], cos, sin).float()
    q_hi = qf[:, :, 32:]
    k_hi = kf[:, :, 32:]

    if ve_bank is not None:
        ve_h = ve_bank.float()
        ve_atom = ve_h[:, q_sz:, :32] + ve_h[:, q_sz:, 32:]
        q_hi_scan = q_hi[:, q_sz:, :] + atom_q[q_sz:].view(1, H - q_sz, 1).float() * ve_atom
        k_hi_scan = k_hi[:, q_sz:, :] + atom_k[q_sz:].view(1, KV - q_sz, 1).float() * ve_atom
    else:
        q_hi_scan = q_hi[:, q_sz:, :]
        k_hi_scan = k_hi[:, q_sz:, :]

    q_hi = torch.cat([q_hi[:, :q_sz, :] * q_scale_m[:, :q_sz, :], q_hi_scan], dim=1)
    k_hi = torch.cat([k_hi[:, :q_sz, :], k_hi_scan], dim=1)

    v = _holo_mix_v(v_in, v_raw, ve_bank, ve_gw_3d, ve_gb_1d, v_sconv_w, same1, same2, same3, vsconv_mode, eps)
    sinks = F.linear(q_in.float(), wsink.float()) if wsink is not None else None
    q_pre = torch.cat([q_lo, q_hi], dim=-1).to(dt)
    k_pre = torch.cat([k_lo, k_hi], dim=-1).to(dt)
    return q_pre, k_pre, v, sinks


def _fa3_rope_sliding_pre(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    wq: torch.Tensor,
    q_scale: torch.Tensor,
    wk: torch.Tensor,
    k_sconv_w: torch.Tensor,
    wv: torch.Tensor,
    v_sconv_w: torch.Tensor,
    wsink: torch.Tensor,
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
    v_conv = static_sconv(v_raw, v_sconv_w, same1, same2, same3).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(dt)
    sinks = F.linear(q_in, wsink.to(dt)).float() if wsink is not None else None
    return q, k, v, sinks


def _fa3_rope_full_pre(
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
    wsink: torch.Tensor,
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
    q = (apply_rope(scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip), cos, sin).float() * ls).to(dt)
    k_raw = F.linear(k_in, wk.to(dt))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = apply_rope(l2_clip(k_conv, qk_clip), cos, sin)
    v_raw = F.linear(v_in, wv.to(dt))
    v_conv = dynamic_sconv(v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(dt)
    sinks = F.linear(q_in, wsink.to(dt)).float() if wsink is not None else None
    return q, k, v, sinks


def _attn_out_and_sconv(
    attn_out: torch.Tensor,
    q_in: torch.Tensor,
    wo_gate: torch.Tensor,
    wo: torch.Tensor,
    pa_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    pa_scale: torch.Tensor = None,
    v_bypass: torch.Tensor = None,
    diag_beta: torch.Tensor = None,
    bypass_w_3d: torch.Tensor = None,
    bypass_b_1d: torch.Tensor = None,
    diag_beta_init: float = 0.35,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(dt)).float())
    av = attn_out.float()
    if v_bypass is not None:
        H = attn_out.shape[1]
        vf = v_bypass.float()
        if vf.shape[1] != H:
            vf = vf.repeat_interleave(H // vf.shape[1], dim=1)
        if bypass_w_3d is not None and bypass_b_1d is not None:
            gd = bypass_w_3d.shape[-1]
            beta_tok = (2.0 * float(diag_beta_init)) * torch.sigmoid(
                F.linear(q_in[:, :gd].float(), bypass_w_3d.view(H, gd).float(), bypass_b_1d.float())
            )
            av = av + beta_tok.unsqueeze(-1) * vf
        elif diag_beta is not None:
            av = av + diag_beta.view(1, H, 1).float() * vf
    gated = (av.reshape(N, -1) * gate).to(dt)
    proj = F.linear(gated, wo.to(dt))
    out = static_sconv(proj, pa_sconv_w, same1, same2, same3).float()
    return out * pa_scale.float() if pa_scale is not None else out


def _mlp_and_sconv(
    mlp_in_f32: torch.Tensor,
    ln_w: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    pm_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    eps: float,
    pm_scale: torch.Tensor = None,
    packed_swiglu: bool = True,
):
    dt = torch.bfloat16 if mlp_in_f32.is_cuda else torch.float32
    h = rms_norm_f32(mlp_in_f32, ln_w, eps).to(dt)
    if packed_swiglu and h.is_cuda and torch.is_grad_enabled():
        act = _PackedSoftcapSwiGLU.apply(h, wg.to(dt), wu.to(dt), float(gate_cap), float(up_cap))
    else:
        gate = F.linear(h, wg.to(dt)).float()
        up = F.linear(h, wu.to(dt)).float()
        act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(dt)
    out = F.linear(act, wd.to(dt))
    res = static_sconv(out, pm_sconv_w, same1, same2, same3).float()
    return res * pm_scale.float() if pm_scale is not None else res


_SLIDE_PRE = _sliding_attn_pre
_FULL_PRE = _full_attn_pre
_HOLO_SLIDE_PRE = _holo_sliding_pre
_HOLO_FULL_PRE = _holo_full_pre
_FA3_ROPE_SLIDE_PRE = _fa3_rope_sliding_pre
_FA3_ROPE_FULL_PRE = _fa3_rope_full_pre
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_and_sconv


def compile_blocks(**kw):
    """Compile the fixed-shape dense projection/norm/short-conv/gate stages; Triton/FA3 attention runs directly."""
    global _SLIDE_PRE, _FULL_PRE, _HOLO_SLIDE_PRE, _HOLO_FULL_PRE, _FA3_ROPE_SLIDE_PRE, _FA3_ROPE_FULL_PRE
    global _ATTN_POST, _MLP_POST, _MSG_GATE
    try:
        torch._dynamo.config.cache_size_limit = max(64, int(getattr(torch._dynamo.config, "cache_size_limit", 8)))
    except Exception:
        pass
    _SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _HOLO_SLIDE_PRE = torch.compile(_holo_sliding_pre, **kw)
    _HOLO_FULL_PRE = torch.compile(_holo_full_pre, **kw)
    _FA3_ROPE_SLIDE_PRE = torch.compile(_fa3_rope_sliding_pre, **kw)
    _FA3_ROPE_FULL_PRE = torch.compile(_fa3_rope_full_pre, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _MLP_POST = torch.compile(_mlp_and_sconv, **kw)
    _MSG_GATE = torch.compile(_msg_gate_fn, **kw)


@contextlib.contextmanager
def uncompiled_blocks():
    """Temporarily execute block pre/post helpers eagerly during variable-length eval (`0` Inductor recompiles)."""
    global _SLIDE_PRE, _FULL_PRE, _HOLO_SLIDE_PRE, _HOLO_FULL_PRE, _FA3_ROPE_SLIDE_PRE, _FA3_ROPE_FULL_PRE
    global _ATTN_POST, _MLP_POST, _MSG_GATE
    saved = (
        _SLIDE_PRE, _FULL_PRE, _HOLO_SLIDE_PRE, _HOLO_FULL_PRE,
        _FA3_ROPE_SLIDE_PRE, _FA3_ROPE_FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE,
    )
    _SLIDE_PRE = _sliding_attn_pre
    _FULL_PRE = _full_attn_pre
    _HOLO_SLIDE_PRE = _holo_sliding_pre
    _HOLO_FULL_PRE = _holo_full_pre
    _FA3_ROPE_SLIDE_PRE = _fa3_rope_sliding_pre
    _FA3_ROPE_FULL_PRE = _fa3_rope_full_pre
    _ATTN_POST = _attn_out_and_sconv
    _MLP_POST = _mlp_and_sconv
    _MSG_GATE = _msg_gate_fn
    try:
        yield
    finally:
        (
            _SLIDE_PRE, _FULL_PRE, _HOLO_SLIDE_PRE, _HOLO_FULL_PRE,
            _FA3_ROPE_SLIDE_PRE, _FA3_ROPE_FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE,
        ) = saved


class Block(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        d_rel, rel_ext, sconv = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"]
        self.layer_idx = layer_idx
        full_every = max(1, int(c.get("full_attn_every", 6)))
        full_offset = int(c.get("full_attn_offset", 5)) % full_every
        self.is_sliding = ((layer_idx % full_every) != full_offset)
        self.is_loop_layer = (c["loop_num_passes"] > 1) and (c["loop_start"] <= layer_idx < c["loop_end"])
        self.is_block_boundary = (layer_idx % c["n_layers_per_attn_res_block"] == 0)
        self.H, self.KV, self.hd, self.d_rel = H, KV, hd, d_rel
        self.window = c["sliding_window_size"]
        self.rel_ext = rel_ext
        self.qk_clip = c["qk_l2_clip_threshold"]
        self.rel_clip = c["rel_l2_clip_threshold"]
        self.gate_cap = c["mlp_gate_softcap"]
        self.up_cap = c["mlp_up_softcap"]
        self.eps = c["eps"]
        self.packed_swiglu = bool(c.get("packed_swiglu", True))
        self.use_sublayer_scale = bool(c.get("sublayer_scale", False))
        self.use_holo_mva = bool(c.get("use_holo_mva", False))
        self.use_fa3_rope = bool(c.get("use_fa3_rope", False)) and (not self.use_holo_mva)
        self.use_sink_proj = bool(c.get("use_sink_proj", True))
        self.holo_ksconv_mode = str(c.get("holo_ksconv_mode", "none"))
        self.holo_vsconv_mode = str(c.get("holo_vsconv_mode", "static_norm"))
        self.full_pos_mode = str(c.get("full_pos_mode", "rope"))
        self.bypass_mode = str(c.get("bypass_mode", "isoctw"))
        self.diag_beta_init = float(c.get("diag_beta_init", 0.35))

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

        if self.use_holo_mva:
            assert hd == 64 and KV == H and H >= 4, f"Holo-MVA requires hd=64, KV==H, H>=4 (got hd={hd}, H={H}, KV={KV})"
            self.has_blex = False
            self.blex_gate_dim = 32
            self.blex_gate_bias_init = -1.5
            self.register_parameter("ve_gate_1d", None)
            self.register_parameter("ve_bias_1d", None)

            n_ve_banks = min(int(c["layers"]), max(0, int(c.get("n_ve_banks", 8))))
            self.ve_gate_dim = min(D, max(1, int(c.get("ve_gate_dim", 32))))
            self.ve_bias_init = float(c.get("ve_bias_init", -1.5))
            self.ve_proj = nn.Linear(D, KV * hd, bias=False) if layer_idx < n_ve_banks else None
            if n_ve_banks > 0:
                self.ve_gate_w = nn.Parameter(torch.zeros(1, KV, self.ve_gate_dim))
                self.ve_gate_b = nn.Parameter(torch.full((KV,), self.ve_bias_init))
            else:
                self.register_parameter("ve_gate_w", None)
                self.register_parameter("ve_gate_b", None)

            self.k_scale = nn.Parameter(torch.ones(KV * hd))
            self.holo_logit = nn.Parameter(torch.zeros(H))
            self.holo_scale_q = nn.Parameter(torch.ones(H))
            self.holo_scale_k = nn.Parameter(torch.ones(H))
            self.atom_q = nn.Parameter(torch.zeros(H))
            self.atom_k = nn.Parameter(torch.zeros(H))
            if self.is_sliding:
                self.register_parameter("ss_gain", None)
            else:
                self.ss_gain = nn.Parameter(torch.zeros(H))

            if self.holo_ksconv_mode == "lo":
                self.k_sconv_lo = nn.Parameter(torch.zeros(sconv, 1, KV * 32))
            else:
                self.register_parameter("k_sconv_lo", None)
            if self.holo_vsconv_mode != "none_raw":
                self.v_sconv = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
            else:
                self.register_parameter("v_sconv", None)

            self.sink_proj = nn.Linear(D, H, bias=False) if self.use_sink_proj else None
            self.rel_linear = None
            self.register_parameter("rel_scale", None)
            self.rel_proj = None

            if self.bypass_mode == "isoctw":
                self.bypass_w = nn.Parameter(torch.zeros(1, H, min(D, 32)))
                self.bypass_b = nn.Parameter(torch.zeros(H))
                self.register_parameter("diag_beta", None)
            elif self.bypass_mode == "static":
                self.diag_beta = nn.Parameter(torch.full((H,), self.diag_beta_init))
                self.register_parameter("bypass_w", None)
                self.register_parameter("bypass_b", None)
            else:
                self.register_parameter("diag_beta", None)
                self.register_parameter("bypass_w", None)
                self.register_parameter("bypass_b", None)
        else:
            self.register_parameter("ve_gate_w", None)
            self.register_parameter("ve_gate_b", None)
            self.register_parameter("k_scale", None)
            self.register_parameter("holo_logit", None)
            self.register_parameter("holo_scale_q", None)
            self.register_parameter("holo_scale_k", None)
            self.register_parameter("atom_q", None)
            self.register_parameter("atom_k", None)
            self.register_parameter("ss_gain", None)
            self.register_parameter("k_sconv_lo", None)
            self.register_parameter("diag_beta", None)
            self.register_parameter("bypass_w", None)
            self.register_parameter("bypass_b", None)

            use_blex = bool(c.get("use_blexmixv", False)) and (not self.use_fa3_rope)
            if use_blex:
                blex_mode = str(c.get("blex_mode", "bound_off3"))
                n_blk_ar = max(1, int(c.get("n_layers_per_attn_res_block", 3)))
                if blex_mode == "bound_off3":
                    self.has_blex = ((layer_idx % n_blk_ar == 0) and layer_idx > 0) or (layer_idx == int(c["layers"]) - 1)
                else:
                    blex_ev = max(1, int(c.get("blex_every", 3)))
                    self.has_blex = ((layer_idx + 1) % blex_ev == 0)
            else:
                self.has_blex = False
            self.blex_gate_dim = min(D, max(1, int(c.get("blex_gate_dim", 32))))
            self.blex_gate_bias_init = float(c.get("blex_gate_bias", -1.5))
            if self.has_blex:
                self.ve_proj = nn.Linear(D, KV * hd, bias=False)
                self.ve_gate_1d = nn.Parameter(torch.zeros(KV * self.blex_gate_dim))
                self.ve_bias_1d = nn.Parameter(torch.full((KV,), self.blex_gate_bias_init))
            else:
                self.ve_proj = None
                self.register_parameter("ve_gate_1d", None)
                self.register_parameter("ve_bias_1d", None)

            if self.is_sliding:
                self.k_sconv = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
                self.v_sconv = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
            else:
                self.k_sconv_static = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
                self.k_sconv_proj = nn.Linear(D, KV * sconv, bias=False)
                self.v_sconv_static = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
                self.v_sconv_proj = nn.Linear(D, KV * sconv, bias=False)

            if self.use_fa3_rope:
                self.sink_proj = nn.Linear(D, H, bias=False) if self.use_sink_proj else None
                self.rel_linear = None
                self.register_parameter("rel_scale", None)
                self.rel_proj = None
            else:
                self.sink_proj = nn.Linear(D, H, bias=False)
                self.rel_linear = nn.Linear(D, H * d_rel, bias=False)
                self.rel_scale = nn.Parameter(torch.ones(H * d_rel))
                self.rel_proj = nn.Linear(d_rel, rel_ext, bias=False)

        self.o_gate_proj = nn.Linear(D, H * hd, bias=False)
        self.o_proj = nn.Linear(H * hd, D, bias=False)

        self.post_attn_sconv = nn.Parameter(torch.zeros(sconv, 1, D))
        self.post_mlp_sconv = nn.Parameter(torch.zeros(sconv, 1, D))
        if self.use_sublayer_scale:
            self.post_attn_scale = nn.Parameter(torch.ones(D))
            self.post_mlp_scale = nn.Parameter(torch.ones(D))
        else:
            self.register_parameter("post_attn_scale", None)
            self.register_parameter("post_mlp_scale", None)

        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)

        if self.is_loop_layer:
            self.q_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.k_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.v_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.mlp_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)

    def forward(self, hidden_states: torch.Tensor, normed_blocks: list, messages, meta, x0_or_ve: torch.Tensor = None):
        dtype = hidden_states.dtype
        block_residual = hidden_states

        if self.use_holo_mva or self.use_fa3_rope:
            (
                doc_start, doc_end, log_scale, same1, same2, same3,
                doc_keep, log_pos, cu_seqlens, max_seqlen,
                cos_loc, sin_loc, cos_glob, sin_glob,
            ) = meta
            wsink_w = self.sink_proj.weight if self.sink_proj is not None else None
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
                if self.use_holo_mva:
                    q_pre, k_pre, v, sinks = _HOLO_SLIDE_PRE(
                        q_in, k_in, v_in,
                        self.q_proj.weight, self.q_scale,
                        self.k_proj.weight, self.k_scale, self.k_sconv_lo,
                        self.v_proj.weight, self.v_sconv, wsink_w,
                        x0_or_ve, self.ve_gate_w, self.ve_gate_b,
                        self.atom_q, self.atom_k,
                        cos_loc, sin_loc, same1, same2, same3,
                        self.H, self.KV, self.hd, self.holo_vsconv_mode, self.eps,
                    )
                    q, k = inkling_holo.holo_scan(
                        q_pre, k_pre, doc_keep, log_pos,
                        self.holo_logit, self.holo_scale_q, self.holo_scale_k, None,
                    )
                else:
                    q, k, v, sinks = _FA3_ROPE_SLIDE_PRE(
                        q_in, k_in, v_in,
                        self.q_proj.weight, self.q_scale,
                        self.k_proj.weight, self.k_sconv,
                        self.v_proj.weight, self.v_sconv, wsink_w,
                        cos_loc, sin_loc, same1, same2, same3,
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
                if self.use_holo_mva:
                    q_pre, k_pre, v, sinks = _HOLO_FULL_PRE(
                        q_in, k_in, v_in,
                        self.q_proj.weight, self.q_scale,
                        self.k_proj.weight, self.k_scale, self.k_sconv_lo,
                        self.v_proj.weight, self.v_sconv, wsink_w,
                        x0_or_ve, self.ve_gate_w, self.ve_gate_b,
                        self.atom_q, self.atom_k, self.ss_gain,
                        cos_glob, sin_glob, log_scale, log_pos,
                        same1, same2, same3,
                        self.H, self.KV, self.hd, self.full_pos_mode, self.holo_vsconv_mode, self.eps,
                    )
                    q, k = inkling_holo.holo_scan(
                        q_pre, k_pre, doc_keep, log_pos,
                        self.holo_logit, self.holo_scale_q, self.holo_scale_k, self.ss_gain,
                    )
                else:
                    q, k, v, sinks = _FA3_ROPE_FULL_PRE(
                        q_in, k_in, v_in,
                        self.q_proj.weight, self.q_scale,
                        self.k_proj.weight, self.k_sconv_static, self.k_sconv_proj.weight,
                        self.v_proj.weight, self.v_sconv_static, self.v_sconv_proj.weight, wsink_w,
                        cos_glob, sin_glob, log_scale, same1, same2, same3,
                        self.H, self.KV, self.hd, self.qk_clip, self.eps,
                    )

            attn_out = flash_sink_varlen_attn(
                q, k, v, sinks, cu_seqlens, max_seqlen, self.is_sliding, self.window if self.is_sliding else -1
            )
            a_f32 = _ATTN_POST(
                attn_out, q_in, self.o_gate_proj.weight, self.o_proj.weight,
                self.post_attn_sconv, same1, same2, same3, self.post_attn_scale,
                v if (self.use_holo_mva and self.bypass_mode != "none") else None,
                self.diag_beta, self.bypass_w, self.bypass_b, self.diag_beta_init,
            )
        else:
            doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, far_or_fl = meta
            x0_b = x0_or_ve if self.has_blex else None
            wve_b = self.ve_proj.weight if self.has_blex else None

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
                    self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                    same1, same2, same3,
                    self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
                    x0_b, wve_b, self.ve_gate_1d, self.ve_bias_1d, self.blex_gate_dim,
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
                    self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                    log_scale, same1, same2, same3,
                    self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
                    x0_b, wve_b, self.ve_gate_1d, self.ve_bias_1d, self.blex_gate_dim,
                )

            if _HAS_TRITON and q.is_cuda:
                if self.is_sliding:
                    attn_out = _InklingTritonAttn.apply(
                        q, k, v, rel_states, self.rel_proj.weight, sinks,
                        doc_start, doc_end, True, self.window, self.rel_ext,
                        bounds_sl,
                    )
                elif _INKLING_SB is not None and isinstance(far_or_fl, _INKLING_SB.FarBandMeta):
                    attn_out = _INKLING_SB.split_band_full_attn(
                        q, k, v, rel_states, self.rel_proj.weight, sinks,
                        None, None, 30.0,
                        doc_start, doc_end, bounds_sl, far_or_fl, self.window, self.rel_ext,
                    )
                else:
                    attn_out = _InklingTritonAttn.apply(
                        q, k, v, rel_states, self.rel_proj.weight, sinks,
                        doc_start, doc_end, False, self.window, self.rel_ext,
                        far_or_fl,
                    )
            else:
                attn_out = inkling_attn_ref(
                    q, k, v, rel_states, self.rel_proj.weight, sinks,
                    cu_seqlens, self.is_sliding, self.window, self.rel_ext,
                )

            a_f32 = _ATTN_POST(
                attn_out, q_in, self.o_gate_proj.weight, self.o_proj.weight,
                self.post_attn_sconv, same1, same2, same3, self.post_attn_scale,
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
            self.post_mlp_scale, self.packed_swiglu,
        )
        return (residual + m_f32).to(dtype), normed_br


class Inkling2Mini(nn.Module):
    def __init__(self, c=CONFIG):
        super().__init__()
        self.c = dict(CONFIG)
        self.c.update(c)
        assert self.c["loop_num_passes"] >= 1
        if self.c["loop_num_passes"] <= 1:
            self.c["loop_end"] = min(int(self.c["loop_end"]), int(self.c["layers"]))
            self.c["loop_start"] = min(int(self.c["loop_start"]), int(self.c["loop_end"]))
        assert 0 <= self.c["loop_start"] <= self.c["loop_end"] <= self.c["layers"]
        if self.c["loop_num_passes"] > 1:
            assert self.c["loop_start"] > 0 and self.c["loop_start"] % self.c["n_layers_per_attn_res_block"] == 0
            assert self.c["loop_end"] % self.c["n_layers_per_attn_res_block"] == 0
        D = self.c["hidden"]
        num_loop = self.c["loop_end"] - self.c["loop_start"]
        self.embed = nn.Embedding(self.c["vocab"], D)
        self.embed_norm = nn.Parameter(torch.ones(D))
        if bool(self.c.get("use_smear", False)):
            self.smear_proj = nn.Parameter(torch.zeros(D))
            self.smear_bias = nn.Parameter(torch.zeros(1))
        else:
            self.register_parameter("smear_proj", None)
            self.register_parameter("smear_bias", None)
        self.layers = nn.ModuleList([Block(self.c, i) for i in range(self.c["layers"])])
        if self.c["loop_num_passes"] > 1 and num_loop > 0:
            self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
        else:
            self.register_parameter("message_queries", None)
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, self.c["vocab"], bias=False)
        hb_mode = str(self.c.get("head_bias_mode", "none"))
        self.head_bias_mode = hb_mode
        if hb_mode == "learn_lse0":
            self.head_bias = nn.Parameter(torch.zeros(self.c["vocab"], dtype=torch.float32))
        elif hb_mode == "fixed_lse0":
            self.register_buffer("head_bias", torch.zeros(self.c["vocab"], dtype=torch.float32))
        else:
            self.register_buffer("head_bias", None, persistent=False)
        self.register_buffer("surface_rows", None, persistent=False)
        self.register_buffer("head_surface_rows", None, persistent=False)
        self.use_holo_mva = bool(self.c.get("use_holo_mva", False))
        self.use_fa3_rope = bool(self.c.get("use_fa3_rope", False)) and (not self.use_holo_mva)
        self.use_logit_softcap = bool(self.c.get("use_logit_softcap", False))
        self.n_ve_banks = min(len(self.layers), max(0, int(self.c.get("n_ve_banks", 8)))) if self.use_holo_mva else 0
        self.emb_drop_p = float(self.c.get("emb_drop", 0.0))
        self._rope_cache = {}
        self._ws_dirty = True

    def _get_rope(self, max_len: int, device: torch.device, theta: float, r_dim: int):
        cap = max(int(self.c.get("seq_len", 32768)), int(max_len), 64)
        key = (device.type, device.index, cap, int(r_dim), float(theta))
        cached = self._rope_cache.get(key)
        if cached is None:
            cached = rope_tables(cap, int(r_dim), float(theta), device)
            self._rope_cache[key] = cached
        return cached

    def set_dropout(self, emb_p: float = 0.0):
        self.emb_drop_p = max(0.0, float(emb_p))

    def set_reg_rates(self, emb_drop: float = 0.0, **kw):
        self.emb_drop_p = max(0.0, float(emb_drop))

    def mark_weights_dirty(self):
        self._ws_dirty = True

    @torch.no_grad()
    def init_weights(self, seed: int):
        g = torch.Generator(device=self.embed.weight.device).manual_seed(seed)

        def tn(shape):
            t = torch.empty(shape, device=self.embed.weight.device)
            return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)

        D = self.c["hidden"]
        sconv_std = self.c.get("sconv_init_std", 0.02)
        a_scale_init = float(self.c.get("attn_out_scale_init", 2.0))
        m_scale_init = float(self.c.get("mlp_out_scale_init", 0.5))
        use_lexsym = bool(self.c.get("use_lexsym_init", True))
        z = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z / D)
        if bool(self.c.get("indep_head", True)):
            g_head = torch.Generator(device=self.lm_head.weight.device).manual_seed(seed + 10007)
            z_h = torch.empty(self.lm_head.weight.shape, device=self.lm_head.weight.device)
            nn.init.trunc_normal_(z_h, 0.0, 1.0, -3.0, 3.0, generator=g_head)
            self.lm_head.weight.copy_(z_h / math.sqrt(D))
        else:
            self.lm_head.weight.copy_(z / math.sqrt(D))

        self.embed_norm.fill_(1.0)
        if self.smear_proj is not None:
            self.smear_proj.zero_()
            self.smear_bias.fill_(-2.0)
        self.norm.fill_(1.0)
        self.final_input_query.zero_()
        if self.message_queries is not None:
            self.message_queries.zero_()
        if self.head_bias is not None:
            self.head_bias.zero_()

        for blk in self.layers:
            for m in blk.modules():
                if isinstance(m, nn.Linear) and (m is not blk.ve_proj):
                    m.weight.copy_(tn(m.weight.shape) / math.sqrt(m.weight.shape[1]))
            if blk.attn_res_query is not None:
                blk.attn_res_query.zero_()
            blk.mlp_res_query.zero_()
            if blk.is_sliding:
                blk.input_layernorm.fill_(1.0)
            else:
                blk.q_input_layernorm.fill_(1.0)
                blk.k_input_layernorm.fill_(1.0)
                blk.v_input_layernorm.fill_(1.0)
            blk.post_attention_layernorm.fill_(1.0)
            blk.q_scale.fill_(1.0)

            if blk.use_holo_mva:
                blk.k_scale.fill_(1.0)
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
                if blk.k_sconv_lo is not None:
                    blk.k_sconv_lo.copy_(tn(blk.k_sconv_lo.shape) * sconv_std)
                if blk.v_sconv is not None:
                    blk.v_sconv.copy_(tn(blk.v_sconv.shape) * sconv_std)
                if blk.diag_beta is not None:
                    blk.diag_beta.fill_(blk.diag_beta_init)
                if blk.bypass_w is not None:
                    blk.bypass_w.zero_()
                if blk.bypass_b is not None:
                    blk.bypass_b.zero_()
                if blk.ve_gate_w is not None:
                    blk.ve_gate_w.zero_()
                    blk.ve_gate_b.fill_(blk.ve_bias_init)
                if use_lexsym:
                    wq_v = blk.q_proj.weight.view(blk.H, blk.hd, D)
                    wk_v = blk.k_proj.weight.view(blk.KV, blk.hd, D)
                    wk_v[q_sz:, 32:, :].copy_(wq_v[q_sz:, 32:, :])
            else:
                if blk.is_sliding:
                    blk.k_sconv.copy_(tn(blk.k_sconv.shape) * sconv_std)
                    blk.v_sconv.copy_(tn(blk.v_sconv.shape) * sconv_std)
                else:
                    blk.k_sconv_static.zero_()
                    blk.v_sconv_static.zero_()
                if blk.rel_scale is not None:
                    blk.rel_scale.fill_(1.0)

            blk.post_attn_sconv.copy_(tn(blk.post_attn_sconv.shape) * sconv_std)
            blk.post_mlp_sconv.copy_(tn(blk.post_mlp_sconv.shape) * sconv_std)
            if blk.use_sublayer_scale:
                blk.post_attn_scale.fill_(a_scale_init)
                blk.post_mlp_scale.fill_(m_scale_init)

        if any(blk.ve_proj is not None for blk in self.layers):
            g_ve = torch.Generator(device=self.embed.weight.device).manual_seed(int(seed) + 77777)
            for blk in self.layers:
                if blk.ve_proj is not None:
                    t_ve = torch.empty(blk.ve_proj.weight.shape, device=self.embed.weight.device)
                    nn.init.trunc_normal_(t_ve, 0.0, 1.0, -3.0, 3.0, generator=g_ve)
                    blk.ve_proj.weight.copy_(t_ve / math.sqrt(blk.ve_proj.weight.shape[1]))
                    if blk.has_blex:
                        blk.ve_gate_1d.zero_()
                        blk.ve_bias_1d.fill_(blk.blex_gate_bias_init)

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        head = self.lm_head.weight.numel()
        non_emb = total - emb - head
        loop_s, loop_e, n_passes = self.c["loop_start"], self.c["loop_end"], self.c["loop_num_passes"]
        loop_layer_params = sum(p.numel() for blk in self.layers[loop_s:loop_e] for p in blk.parameters())
        mq_numel = self.message_queries.numel() if self.message_queries is not None else 0
        msg_gate_params = (
            sum(
                p.numel()
                for blk in self.layers[loop_s:loop_e]
                if blk.is_loop_layer
                for g in (blk.q_msg_gate, blk.k_msg_gate, blk.v_msg_gate, blk.mlp_msg_gate)
                for p in g.parameters()
            )
            if (n_passes > 1 and loop_e > loop_s)
            else 0
        )
        logical_non_emb = (
            (non_emb - msg_gate_params - mq_numel)
            + max(0, n_passes - 1) * (loop_layer_params + mq_numel)
        )
        return dict(
            total_params=total,
            embed_params=emb,
            lm_head_params=head,
            embed_plus_head_params=emb + head,
            non_embed_params=non_emb,
            active_non_embed_params=non_emb,
            logical_non_embed_activations=logical_non_emb,
        )

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes=None):
        """ids [N] (flattened windows) -> final-normed hidden states [N, D] (bf16 on CUDA, fp32 on CPU)."""
        n_passes = self.c["loop_num_passes"] if num_passes is None else int(num_passes)
        if self.message_queries is None:
            n_passes = 1
        eps = self.c["eps"]
        n_tok = ids.numel()
        act_dt = torch.bfloat16 if ids.is_cuda else torch.float32

        if self.use_holo_mva or self.use_fa3_rope:
            if max_seqlen <= 0:
                max_seqlen = int((cu_seqlens[1:] - cu_seqlens[:-1]).max()) if cu_seqlens.numel() > 1 else n_tok
            doc_start, doc_end, doc_pos, log_scale, same1, same2, same3, doc_keep, log_pos = build_doc_meta_holo(
                cu_seqlens, n_tok, self.c["log_scaling_n_floor"], self.c["log_scaling_alpha"]
            )
            r_dim = 32 if self.use_holo_mva else int(self.c["head_dim"])
            theta_glob = float(self.c.get("rope_theta", 1000000.0))
            theta_loc = float(self.c.get("rope_theta_local", 10000.0))
            rc_g, rs_g = self._get_rope(max_seqlen, ids.device, theta_glob, r_dim)
            pos_cl = doc_pos.long().clamp(min=0, max=rc_g.shape[0] - 1)
            cos_glob = rc_g.index_select(0, pos_cl)
            sin_glob = rs_g.index_select(0, pos_cl)
            if abs(theta_loc - theta_glob) > 1e-6:
                rc_l, rs_l = self._get_rope(max_seqlen, ids.device, theta_loc, r_dim)
                cos_loc = rc_l.index_select(0, pos_cl)
                sin_loc = rs_l.index_select(0, pos_cl)
            else:
                cos_loc, sin_loc = cos_glob, sin_glob
            meta = (
                doc_start, doc_end, log_scale, same1, same2, same3,
                doc_keep, log_pos, cu_seqlens, int(max_seqlen),
                cos_loc, sin_loc, cos_glob, sin_glob,
            )
        else:
            doc_start, doc_end, log_scale, same1, same2, same3 = build_doc_meta(
                cu_seqlens, n_tok, self.c["log_scaling_n_floor"], self.c["log_scaling_alpha"]
            )
            if _HAS_TRITON and ids.is_cuda:
                if _INKLING_SB is not None and bool(self.c.get("use_split_band", True)):
                    bounds_sl = inkling_attn_fused.precompute_sliding_bounds(
                        doc_start, doc_end, n_tok, self.c["sliding_window_size"], torch.is_grad_enabled()
                    )
                    far_or_fl = _INKLING_SB.build_far_meta(
                        doc_start=doc_start,
                        doc_end=doc_end,
                        cu_seqlens=cu_seqlens,
                        n_tokens=n_tok,
                        split_w=int(self.c["sliding_window_size"]),
                        max_seqlen=int(max_seqlen),
                        max_ctx=int(self.c["seq_len"]),
                        far_rel_ranks=0,
                        kv_heads=int(self.c["kv_heads"]),
                        hd=int(self.c["head_dim"]),
                        act_dtype=act_dt,
                    )
                else:
                    bounds_sl, far_or_fl = inkling_attn_fused.precompute_attn_bounds(
                        doc_start, doc_end, n_tok, self.c["sliding_window_size"], torch.is_grad_enabled()
                    )
            else:
                bounds_sl, far_or_fl = None, None
            meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, far_or_fl)

        if self.surface_rows is not None and self.surface_rows.numel() > 0:
            x_emb = LEX.embed(ids, self.embed.weight, self.surface_rows)
        else:
            x_emb = self.embed(ids)
        if self.training and self.emb_drop_p > 0.0:
            x_emb = F.dropout(x_emb, p=self.emb_drop_p, training=True)
        hidden_states = rms_norm(x_emb, self.embed_norm, eps).to(act_dt)
        if self.smear_proj is not None:
            g_sm = 0.20 * torch.sigmoid(
                F.linear(hidden_states, self.smear_proj.unsqueeze(0).to(act_dt)).float() + self.smear_bias.float()
            )
            if hidden_states.shape[0] > 1:
                prev_h = F.pad(hidden_states[:-1].float() * same1, (0, 0, 1, 0))
            else:
                prev_h = torch.zeros_like(hidden_states, dtype=torch.float32)
            hidden_states = ((1.0 - g_sm) * hidden_states.float() + g_sm * prev_h).to(act_dt)
        x0 = hidden_states
        if self.use_holo_mva and self.n_ve_banks > 0:
            KV, hd = int(self.c["kv_heads"]), int(self.c["head_dim"])
            ve_banks = [
                F.linear(x0, self.layers[b].ve_proj.weight.to(act_dt)).view(n_tok, KV, hd)
                for b in range(self.n_ve_banks)
            ]
        else:
            ve_banks = None
        normed_blocks: list = []

        use_ckpt = torch.is_grad_enabled() and self.c.get("checkpoint_loop", True)
        if n_passes == 1:
            for li, blk in enumerate(self.layers):
                x0_arg = ve_banks[li % self.n_ve_banks] if ve_banks is not None else (None if self.use_holo_mva else x0)
                if use_ckpt:
                    new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, None, meta, x0_arg, use_reentrant=False)
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, None, meta, x0_arg)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h
        else:
            loop_start, loop_end = self.c["loop_start"], self.c["loop_end"]

            for li, blk in enumerate(self.layers[:loop_start]):
                x0_arg = ve_banks[li % self.n_ve_banks] if ve_banks is not None else (None if self.use_holo_mva else x0)
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta, x0_arg)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

            pre_loop_hidden = hidden_states
            pre_loop_blocks = list(normed_blocks)
            num_pre_loop_blocks = len(pre_loop_blocks)

            for off, blk in enumerate(self.layers[loop_start:loop_end]):
                li = loop_start + off
                x0_arg = ve_banks[li % self.n_ve_banks] if ve_banks is not None else (None if self.use_holo_mva else x0)
                if use_ckpt:
                    new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, None, meta, x0_arg, use_reentrant=False)
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, None, meta, x0_arg)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

            for _ in range(1, n_passes):
                prev_blocks = normed_blocks[num_pre_loop_blocks + 1:]
                prev_hidden = hidden_states
                hidden_states = pre_loop_hidden
                normed_blocks = list(pre_loop_blocks)
                all_msgs = message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps)
                for off, blk in enumerate(self.layers[loop_start:loop_end]):
                    li = loop_start + off
                    x0_arg = ve_banks[li % self.n_ve_banks] if ve_banks is not None else (None if self.use_holo_mva else x0)
                    msgs_i = all_msgs[off].unbind(0)
                    if use_ckpt:
                        new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, msgs_i, meta, x0_arg, use_reentrant=False)
                    else:
                        new_h, nbr = blk(hidden_states, normed_blocks, msgs_i, meta, x0_arg)
                    if nbr is not None:
                        normed_blocks = [*normed_blocks, nbr]
                    hidden_states = new_h

            for off, blk in enumerate(self.layers[loop_end:]):
                li = loop_end + off
                x0_arg = ve_banks[li % self.n_ve_banks] if ve_banks is not None else (None if self.use_holo_mva else x0)
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta, x0_arg)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

        final_h = _BLOCK_AR(normed_blocks, hidden_states, self.final_input_query, eps)
        return rms_norm_f32(final_h, self.norm, eps).to(act_dt)


# ==============================================================================
# Spec 8.2 Inference Wrapper & Checkpoint Loader
# ==============================================================================
class _M:
    """Spec 8.2 pure static causal LM wrapper (zero cross-window or cross-session state)."""

    def __init__(
        self,
        model: Inkling2Mini,
        tok,
        device: torch.device,
        context: int,
        num_passes=None,
        extra_models=None,
        ens_weights=None,
        ens_temps=None,
    ):
        self.model = model
        self.models = [model] + (list(extra_models) if extra_models else [])
        n_m = len(self.models)
        self.ens_weights = [float(w) for w in ens_weights] if ens_weights else [1.0 / n_m] * n_m
        self.ens_temps = [float(t) for t in ens_temps] if ens_temps else [1.0] * n_m
        self.tok = tok
        self.device = torch.device(device)
        self.bos_id = None
        self.eos_id = int(model.c.get("eos_id", EOS_ID))
        self.context = int(context)
        self.num_passes = num_passes
        self._is_custom = isinstance(tok, CopyTikTok)
        self._head_casts = [None] * n_m

    def _get_head_weight(self, m_idx: int, dtype: torch.dtype) -> torch.Tensor:
        mdl = self.models[m_idx]
        w_base = mdl.lm_head.weight
        hsr = mdl.head_surface_rows
        hsr_ver = -1 if (hsr is None or hsr.numel() == 0) else int(hsr._version)
        key = (int(w_base.data_ptr()), int(w_base._version), hsr_ver, dtype, w_base.device)
        cached = self._head_casts[m_idx]
        if cached is not None and cached[0] == key:
            return cached[1]
        W = w_base
        if hsr is not None and hsr.numel() > 0:
            W = LEX.compose_vocab(W, hsr)
        W = W.to(dtype).contiguous()
        self._head_casts[m_idx] = (key, W)
        return W

    def eval(self):
        for m in self.models:
            m.eval()
        return self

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
        return self.tok.decode([int(i) for i in ids], skip_special_tokens=False)

    @torch.no_grad()
    def _run_one_seq(self, m_idx: int, ids_1d: torch.Tensor) -> torch.Tensor:
        mdl = self.models[m_idx]
        cu, mx = doc_boundaries(ids_1d.unsqueeze(0), eos_id=self.eos_id)
        h = mdl.hidden(ids_1d, cu, mx, num_passes=self.num_passes)
        W = self._get_head_weight(m_idx, h.dtype)
        hb = mdl.head_bias
        hb_f = hb.float() if hb is not None else None
        use_sc = bool(mdl.c.get("use_logit_softcap", False))
        N = int(ids_1d.numel())
        V = int(W.shape[0])
        out = torch.empty((N, V), dtype=torch.float32, device=self.device)
        inv_t = float(mdl.c.get("inv_temp", 1.0)) / max(1e-6, float(self.ens_temps[m_idx]))
        for i in range(0, N, 4096):
            lg = F.linear(h[i : i + 4096], W).float()
            if use_sc:
                lg = logit_softcap_23(lg)
            if hb_f is not None:
                lg = lg + hb_f
            out[i : i + 4096] = lg * inv_t if abs(inv_t - 1.0) > 1e-8 else lg
        return out

    @torch.no_grad()
    def logits(self, ids: torch.Tensor):
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context
        if len(self.models) == 1:
            cu, mx = doc_boundaries(ids, eos_id=self.eos_id)
            h = self.model.hidden(ids.reshape(-1), cu, mx, num_passes=self.num_passes)
            W = self._get_head_weight(0, h.dtype)
            hb = self.model.head_bias
            hb_f = hb.float() if hb is not None else None
            use_sc = bool(self.model.c.get("use_logit_softcap", False))
            inv_t = float(self.model.c.get("inv_temp", 1.0)) / max(1e-6, float(self.ens_temps[0]))
            V = int(W.shape[0])
            out = torch.empty((B * T, V), dtype=torch.float32, device=self.device)
            for i in range(0, B * T, 4096):
                lg = F.linear(h[i : i + 4096], W).float()
                if use_sc:
                    lg = logit_softcap_23(lg)
                if hb_f is not None:
                    lg = lg + hb_f
                out[i : i + 4096] = lg * inv_t if abs(inv_t - 1.0) > 1e-8 else lg
            return out.view(B, T, V)

        V = int(self.model.lm_head.weight.shape[0])
        out_all = torch.empty((B, T, V), dtype=torch.float32, device=self.device)
        for b in range(B):
            acc = None
            for m_idx in range(len(self.models)):
                w_m = float(self.ens_weights[m_idx])
                if w_m <= 0.0:
                    continue
                lp = F.log_softmax(self._run_one_seq(m_idx, ids[b]), dim=-1) + math.log(w_m)
                acc = lp if acc is None else torch.logaddexp(acc, lp)
            out_all[b] = acc
        return out_all


_CUDA_PRECAST_LINEARS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "ve_proj",
    "k_sconv_proj",
    "v_sconv_proj",
    "o_gate_proj",
    "o_proj",
    "sink_proj",
    "rel_linear",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def _precast_eval_linears_(mdl: Inkling2Mini, dev: torch.device) -> None:
    """Pre-cast CUDA-BF16 trunk nn.Linear weights once at score load() (0.0 numerical diff, ~14s faster scoring)."""
    if dev.type != "cuda":
        return
    with torch.no_grad():
        for blk in mdl.layers:
            for attr in _CUDA_PRECAST_LINEARS:
                mod = getattr(blk, attr, None)
                if isinstance(mod, nn.Linear) and mod.weight.dtype == torch.float32:
                    mod.weight.data = mod.weight.data.to(torch.bfloat16)
            if blk.is_loop_layer:
                for g_attr in ("q_msg_gate", "k_msg_gate", "v_msg_gate", "mlp_msg_gate"):
                    gm = getattr(blk, g_attr, None)
                    if gm is not None and gm.down_proj.weight.dtype == torch.float32:
                        gm.down_proj.weight.data = gm.down_proj.weight.data.to(torch.bfloat16)


def load(out_dir: str, device, num_passes=None):
    dev = torch.device(device)
    with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    custom_path = os.path.join(out_dir, "custom_tok.json")
    if os.path.isfile(custom_path):
        tok = CopyTikTok.load(custom_path)
    else:
        from tokenizers import Tokenizer
        tok_path = resolve_tokenizer_path(os.path.join(out_dir, "tokenizer.json"), cfg.get("tokenizer_path", ""))
        tok = Tokenizer.from_file(tok_path)

    ens_cfg = cfg.get("ensemble")
    if ens_cfg and len(ens_cfg.get("members", [])) >= 2:
        models_loaded = []
        for mem in ens_cfg["members"]:
            with torch.device("meta"):
                m_i = Inkling2Mini(mem["model"])
            sd_i = torch.load(os.path.join(out_dir, mem["weights_file"]), map_location=dev, weights_only=True)
            m_i.load_state_dict(sd_i, strict=True, assign=True)
            _precast_eval_linears_(m_i, dev)
            m_i.eval()
            models_loaded.append(m_i)
        return _M(
            models_loaded[0],
            tok,
            dev,
            int(cfg["model"]["seq_len"]),
            num_passes=num_passes,
            extra_models=models_loaded[1:],
            ens_weights=ens_cfg.get("weights"),
            ens_temps=ens_cfg.get("temps"),
        )

    with torch.device("meta"):
        model = Inkling2Mini(cfg["model"])
    sd = torch.load(os.path.join(out_dir, "model.pt"), map_location=dev, weights_only=True)
    model.load_state_dict(sd, strict=True, assign=True)
    _precast_eval_linears_(model, dev)
    model.eval()
    return _M(model, tok, dev, int(cfg["model"]["seq_len"]), num_passes=num_passes)
