"""CopyFormer-MoE-428M + End-to-End Causal Transducer-Suffix Copy Head (`SuffixCopyGate`) +
Full-Model Causal KV-Cached Dynamic Evaluation (Krause-RMS) + Causal Pointer-Sentinel Continuous Cache (`sr-42/exp02`).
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

BOS_ID, EOS_ID = 128000, 128001
N_COPY_SLOTS = 4
N_COPY_FEATS = 8

ISO_HOMO_COPY_BPE_PAT = (
    r'[\r\n]+ *\p{N}{1,6}\t|'
    r'(?:\\\\[nrt])+[\t ]*|(?:\\[nrt])+[\t ]*|'
    r' ?(?:\\\\["\'\\])+[^\s\\\p{L}\p{N}"]*| ?(?:\\["\'\\])+[^\s\\\p{L}\p{N}"]*|\\u[0-9a-fA-F]{4}|'
    r'(?:\'s|\'t|\'re|\'ve|\'m|\'ll|\'d)|'
    r'[^\r\n\t"\p{L}\p{N}\\]?\p{L}+|\p{N}{1,3}|'
    r' ?[^\s\\\p{L}\p{N}]+|\\+|[\r\n]+[\t ]*|\t+| +|\s+'
)

DEFAULT_TOKENIZER_PATHS = (
    "/data/tokenizer/tokenizer.json",
    "/task/tokenizer/tokenizer.json",
)

CONFIG = dict(
    vocab=32768,
    bos_id=32757,
    eos_id=32758,
    eot_id=-1,
    hidden=768,
    inter_shared=768,
    inter_exp=1024,
    num_experts=8,
    top_k=2,
    layers=16,
    heads=12,
    kv_heads=12,
    head_dim=64,
    rope_dim=32,
    unet_skips=True,
    atom_init=0.25,
    window_schedule=(1024, 2048, 4096, -1),
    rope_theta=500000.0,
    eps=1e-5,
    seq_len=32768,
    use_suffix_copy=True,
    copy_bias_cap=24.0,
)

_FA3 = None
_FA3_CAPS = {}


def fa3():
    global _FA3
    if _FA3 is None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from kernels import get_kernel
        _FA3 = get_kernel("kernels-community/flash-attn3", version=1)
    return _FA3


def _fa3_fn_supports(fn_name: str, kw: str) -> bool:
    key = (fn_name, kw)
    if key not in _FA3_CAPS:
        try:
            fn = getattr(fa3(), fn_name)
            _FA3_CAPS[key] = kw in inspect.signature(fn).parameters
        except Exception:
            _FA3_CAPS[key] = False
    return _FA3_CAPS[key]


# --------------------------------------------------------------------------- Tokenizer & Transducer Tables
class CopyTikTok:
    """Lossless byte-level BPE tokenizer backed by tiktoken with O(N) bit-exact UTF-8 character offsets."""

    def __init__(self, pat_str: str, mergeable_ranks: dict, special_tokens: dict,
                 vocab_size: int, bos_id: int, eos_id: int):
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
                    out[i] = (pos, pos + cl)
                    pos += cl
                    continue
            buf += pb[tid]
            s = buf.decode("utf-8", errors="ignore")
            c_tot = len(s)
            start = pos
            if c_tot > read:
                pos += c_tot - read
                read = c_tot
            if len(s.encode("utf-8")) == len(buf):
                buf = b""
                read = 0
            out[i] = (start, pos)
        return out

    def save(self, path: str):
        tokens_b64 = [None] * self.vocab_size
        for b_seq, idx in self.mergeable_ranks.items():
            tokens_b64[idx] = base64.b64encode(b_seq).decode("ascii")
        payload = {
            "type": "copy_tiktok_v1",
            "pat_str": self.pat_str,
            "vocab_size": self.vocab_size,
            "bos_id": self.bos_id,
            "eos_id": self.eos_id,
            "special_tokens": self.special_tokens,
            "tokens_b64": tokens_b64,
        }
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)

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


def resolve_tokenizer_path(tok_path: str = None, data_dir: str = None) -> str:
    cands = []
    if tok_path:
        cands.append(tok_path)
    if data_dir:
        cands.append(os.path.join(data_dir, "tokenizer", "tokenizer.json"))
        cands.append(os.path.join(data_dir, "tokenizer.json"))
    cands.extend(DEFAULT_TOKENIZER_PATHS)
    for p in cands:
        if p and os.path.isfile(p):
            return p
    raise FileNotFoundError(f"Could not locate source tokenizer.json in {cands}")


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
    """Builds strictly tokenizer-derived transducer tables:
      - phi_train: [V] int64 conjugate target for HomoConj-CE
      - bij_lut: [V] int64 symmetric raw<->esc bijection
      - canon_lut: [V] int32 canonical token ID (collapses cat -n gutters, \\n, and JSON escapes to raw)
      - raw_to_esc: [V] int32 raw/gutter token ID -> RFC-8259 JSON-escaped token ID (-1 if none/same)
    """
    phi_train = np.full(vocab_size, -1, dtype=np.int64)
    bij_lut = np.full(vocab_size, -1, dtype=np.int64)
    canon_lut = np.arange(vocab_size, dtype=np.int32)
    raw_to_esc = np.full(vocab_size, -1, dtype=np.int32)
    stats = {"n_bij_pairs": 0, "n_sec_escape": 0, "n_gutter_trans": 0}
    if not isinstance(tok, CopyTikTok):
        return phi_train, bij_lut, canon_lut, raw_to_esc, stats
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
                raw_to_esc[int(tid)] = int(dst)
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
            if 0 <= esc_nl_id < vocab_size and esc_nl_id not in specials_set and tid_i != esc_nl_id:
                raw_to_esc[tid_i] = int(esc_nl_id)
                if phi_train[tid_i] < 0:
                    phi_train[tid_i] = int(esc_nl_id)
                    n_gut += 1
    stats["n_bij_pairs"] = n_bij
    stats["n_sec_escape"] = n_sec
    stats["n_gutter_trans"] = n_gut
    return phi_train, bij_lut, canon_lut, raw_to_esc, stats


def build_vocab_role_tables(tok, vocab_size: int, bos_id, eos_id: int):
    is_ident = np.zeros(vocab_size, dtype=bool)
    has_lt_gt = np.zeros(vocab_size, dtype=bool)
    has_q_bs = np.zeros(vocab_size, dtype=bool)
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
    for sid in (bos_id, eos_id, eh_id, eot_id):
        if sid is not None and 0 <= int(sid) < vocab_size:
            specials_set.add(int(sid))
    for tid in range(vocab_size):
        if tid in specials_set:
            has_lt_gt[tid] = True
            continue
        b = pb[tid]
        if not b:
            continue
        if b"<" in b or b">" in b:
            has_lt_gt[tid] = True
        if b'"' in b or b"\\" in b:
            has_q_bs[tid] = True
        for ch in b:
            if (65 <= ch <= 90) or (97 <= ch <= 122) or ch == 95:
                is_ident[tid] = True
                break
    return {
        "pb": pb,
        "is_ident": is_ident,
        "has_lt_gt": has_lt_gt,
        "has_q_bs": has_q_bs,
        "eh_id": -1 if eh_id is None else int(eh_id),
        "eot_id": -1 if eot_id is None else int(eot_id),
        "bos_id": -1 if bos_id is None else int(bos_id),
        "eos_id": int(eos_id),
    }


def compute_causal_role_and_reset(
    ids_list,
    role_tbl: dict,
    w_tool_call: float = 1.50,
    w_think_ident: float = 0.35,
    w_think_other: float = 0.15,
    w_tool_ident: float = 0.70,
    w_tool_other: float = 0.35,
    w_user: float = 0.50,
    w_reply: float = 0.50,
):
    """Strictly causal left-to-right token role weight, EOS reset, and post-token causal state scanner (0 lookahead).
    Returns:
      - w: float32[n], role weight for target ids_list[i]
      - reset_on_tgt: bool[n], True when ids_list[i] is BOS/EOS
      - state_after: uint8[n], strictly causal parser state AFTER observing ids_list[0..i]:
          bit 0 (1): inside <tool_call>
          bit 1 (2): inside JSON string inside <tool_call>
          bit 2 (4): inside <think>
    """
    n = len(ids_list)
    w = np.zeros(n, dtype=np.float32)
    reset_on_tgt = np.zeros(n, dtype=np.bool_)
    state_after = np.zeros(n, dtype=np.uint8)
    if n == 0:
        return w, reset_on_tgt, state_after
    pb = role_tbl["pb"]
    is_ident = role_tbl["is_ident"]
    has_lt_gt = role_tbl["has_lt_gt"]
    has_q_bs = role_tbl["has_q_bs"]
    eh_id = role_tbl["eh_id"]
    eot_id = role_tbl["eot_id"]
    bos_id = role_tbl["bos_id"]
    eos_id = role_tbl["eos_id"]
    V = len(pb)

    role = 0  # 1=asst, 2=user, 3=system, 4=tool
    sub = 0   # 1=think, 2=tool_call, 3=tool_response
    in_hdr = False
    in_jstr = False
    esc_bs = False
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
                in_jstr = False
                esc_bs = False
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
                in_jstr = False
                esc_bs = False
                is_ctrl = True
            elif tid == eot_id or tail.endswith(b"<|im_end|>"):
                role = 0
                sub = 0
                in_hdr = False
                in_jstr = False
                esc_bs = False
                is_ctrl = True
            elif tid == eh_id:
                in_hdr = False
                in_jstr = False
                esc_bs = False
                is_ctrl = True
                if tail.endswith(b"assistant<|end_header_id|>"):
                    role, sub = 1, 0
                elif tail.endswith(b"user<|end_header_id|>"):
                    role, sub = 2, 0
                elif tail.endswith(b"system<|end_header_id|>"):
                    role, sub = 3, 0
                else:
                    role, sub = 4, 0
            elif not in_hdr:
                recent = tail[-(len(b_tok) + 16):]
                if b"<|im_start|>system" in recent:
                    role, sub, in_jstr, esc_bs = 3, 0, False, False
                elif b"<|im_start|>assistant" in recent:
                    role, sub, in_jstr, esc_bs = 1, 0, False, False
                elif b"<|im_start|>user" in recent:
                    role, sub, in_jstr, esc_bs = 2, 0, False, False
                elif b"<|im_start|>tool" in recent:
                    role, sub, in_jstr, esc_bs = 4, 0, False, False
                elif b"<think>" in recent:
                    sub, in_jstr, esc_bs = 1, False, False
                elif sub == 1 and b"</think>" in recent:
                    sub, is_ctrl = 0, True
                elif b"<tool_call>" in recent:
                    sub, in_jstr, esc_bs = 2, False, False
                elif sub == 2 and b"</tool_call>" in recent:
                    sub, in_jstr, esc_bs, is_ctrl = 0, False, False, True
                elif b"<tool_response>" in recent:
                    sub, in_jstr, esc_bs = 3, False, False
                elif sub == 3 and b"</tool_response>" in recent:
                    sub, is_ctrl = 0, True

        if sub == 2:
            if has_q_bs[tid]:
                for ch in pb[tid]:
                    if esc_bs:
                        esc_bs = False
                    elif ch == 92:  # backslash
                        esc_bs = True
                    elif ch == 34:  # unescaped quote
                        in_jstr = not in_jstr
            else:
                esc_bs = False

        st = 0
        if sub == 2:
            st = 3 if in_jstr else 1
        elif sub == 1:
            st = 4
        state_after[i] = st

        if prev_id == eos_id or in_hdr or is_ctrl:
            w[i] = 0.0
            prev_id = tid
            continue

        ident = bool(is_ident[tid])
        if sub == 2:
            w[i] = w_tool_call
        elif sub == 1:
            w[i] = w_think_ident if ident else w_think_other
        elif sub == 3 or role == 4:
            w[i] = w_tool_ident if ident else w_tool_other
        elif role == 3:
            w[i] = 0.0
        elif role == 1:
            w[i] = w_reply if ident else 0.35 * w_reply
        elif role == 2:
            w[i] = w_user if ident else 0.50 * w_user
        else:
            w[i] = 0.50 if ident else 0.20
        prev_id = tid
    return w, reset_on_tgt, state_after


# --------------------------------------------------------------------------- Vectorized Strictly Causal Suffix Matcher
_SM64_C1 = np.uint64(0xBF58476D1CE4E5B9)
_SM64_C2 = np.uint64(0x94D049BB133111EB)
_SM64_C3 = np.uint64(0x9E3779B97F4A7C15)
_H_B1_I = 0x9E3779B97F4A7C15
_H_B2_I = (_H_B1_I * _H_B1_I) & 0xFFFFFFFFFFFFFFFF
_H_B4_I = (_H_B2_I * _H_B2_I) & 0xFFFFFFFFFFFFFFFF
_H_B8_I = (_H_B4_I * _H_B4_I) & 0xFFFFFFFFFFFFFFFF
_HASH_B1 = np.uint64(_H_B1_I)
_HASH_B2 = np.uint64(_H_B2_I)
_HASH_B4 = np.uint64(_H_B4_I)
_HASH_B8 = np.uint64(_H_B8_I)
_DOC_MUL = np.uint64(0xD1B54A32D192ED03)


def _splitmix64_np(x: np.ndarray) -> np.ndarray:
    z = x.astype(np.uint64, copy=True) + _SM64_C3
    z = (z ^ (z >> np.uint64(30))) * _SM64_C1
    z = (z ^ (z >> np.uint64(27))) * _SM64_C2
    return z ^ (z >> np.uint64(31))


def causal_suffix_match_np(
    ids_np: np.ndarray,
    canon_lut: np.ndarray,
    raw_to_esc: np.ndarray,
    state_after: np.ndarray,
    eos_id: int,
    bos_id: int = -1,
    orders=(2, 3, 4, 6, 8, 12, 16),
):
    """Zero-loop vectorized O(T log T) strictly causal transducer-canonicalized suffix matcher.
    At every position t (predicting ids[t+1]), inspects ONLY ids[0..t] within the same document.
    Returns:
      - copy_ids: int32[T, 4] (slot0=raw, slot1=json_esc, slot2=2nd_recent_alt, slot3=think_alt; -1 if none)
      - copy_feats: float32[T, 8] (strictly causal scalar features)
    """
    ids = np.asarray(ids_np, dtype=np.int32)
    T = int(ids.shape[0])
    copy_ids = np.full((T, N_COPY_SLOTS), -1, dtype=np.int32)
    copy_feats = np.zeros((T, N_COPY_FEATS), dtype=np.float32)
    if T <= 2:
        if T > 0 and state_after is not None:
            st = np.asarray(state_after, dtype=np.uint8)
            copy_feats[:, 3] = ((st & 1) != 0).astype(np.float32)
            copy_feats[:, 4] = ((st & 2) != 0).astype(np.float32)
        return copy_ids, copy_feats

    V = int(canon_lut.shape[0])
    ids_safe = np.clip(ids, 0, V - 1)
    c_tok = canon_lut[ids_safe]
    is_sep = (ids == int(eos_id))
    if bos_id is not None and int(bos_id) >= 0:
        is_sep = is_sep | (ids == int(bos_id))
    doc_id = np.cumsum(is_sep, dtype=np.uint64)
    # Mix token + doc_id so n-grams never match across EOS/BOS document boundaries
    h1 = _splitmix64_np(c_tok.astype(np.uint64) ^ (doc_id * _DOC_MUL))

    # Prefix-doubling rolling hashes for all orders in (2, 3, 4, 6, 8, 12, 16) in 7 array ops
    hashes = {1: h1}
    with np.errstate(over="ignore"):
        if T >= 2:
            h2 = np.empty(T, dtype=np.uint64)
            h2[0] = h1[0]
            h2[1:] = h1[1:] * _HASH_B1 + h1[:-1]
            hashes[2] = h2
        if T >= 3:
            h3 = np.empty(T, dtype=np.uint64)
            h3[:2] = 0
            h3[2:] = hashes[2][2:] * _HASH_B1 + h1[:-2]
            hashes[3] = h3
        if T >= 4:
            h4 = np.empty(T, dtype=np.uint64)
            h4[:3] = 0
            h4[3:] = hashes[2][3:] * _HASH_B2 + hashes[2][1:-2]
            hashes[4] = h4
        if T >= 6:
            h6 = np.empty(T, dtype=np.uint64)
            h6[:5] = 0
            h6[5:] = hashes[4][5:] * _HASH_B2 + hashes[2][1:-4]
            hashes[6] = h6
        if T >= 8:
            h8 = np.empty(T, dtype=np.uint64)
            h8[:7] = 0
            h8[7:] = hashes[4][7:] * _HASH_B4 + hashes[4][3:-4]
            hashes[8] = h8
        if T >= 12:
            h12 = np.empty(T, dtype=np.uint64)
            h12[:11] = 0
            h12[11:] = hashes[8][11:] * _HASH_B4 + hashes[4][3:-8]
            hashes[12] = h12
        if T >= 16:
            h16 = np.empty(T, dtype=np.uint64)
            h16[:15] = 0
            h16[15:] = hashes[8][15:] * _HASH_B8 + hashes[8][7:-8]
            hashes[16] = h16

    st = np.asarray(state_after, dtype=np.uint8) if state_after is not None else np.zeros(T, dtype=np.uint8)
    in_think = (st & 4) != 0

    best_prev1 = np.full(T, -1, dtype=np.int32)
    best_order = np.zeros(T, dtype=np.int16)
    best_agree = np.zeros(T, dtype=np.bool_)
    best_alt_tok = np.full(T, -1, dtype=np.int32)
    best_th_prev = np.full(T, -1, dtype=np.int32)
    best_th_order = np.zeros(T, dtype=np.int16)

    for k in orders:
        if k > T or k not in hashes:
            continue
        M = T - k + 1
        hk = hashes[k][k - 1:]
        # Mix doc_id[t] and verify k-gram doesn't straddle a doc boundary via doc_id[t] == doc_id[t-k+1]
        same_doc_gram = (doc_id[k - 1:] == doc_id[:M])
        # Use stable mergesort so equal hashes are strictly ordered by ascending position!
        order_idx = np.argsort(hk, kind="mergesort")
        h_s = hk[order_idx]
        pos_s = (order_idx + (k - 1)).astype(np.int32)
        gram_ok_s = same_doc_gram[order_idx]

        # 1st most recent strictly causal match: i-1 in sorted order
        eq1 = np.zeros(M, dtype=np.bool_)
        if M > 1:
            eq1[1:] = (h_s[1:] == h_s[:-1]) & gram_ok_s[1:] & gram_ok_s[:-1]
        m1_idx = np.flatnonzero(eq1)
        if m1_idx.size > 0:
            t_hit = pos_s[m1_idx]
            p1_hit = pos_s[m1_idx - 1]
            # Strict doc isolation & non-separator continuation check (p1_hit + 1 <= t_hit)
            nxt1 = ids[p1_hit + 1]
            ok1 = (doc_id[p1_hit] == doc_id[t_hit]) & (~is_sep[p1_hit + 1]) & (nxt1 >= 0) & (nxt1 < V)
            if ok1.any():
                t_ok = t_hit[ok1]
                p1_ok = p1_hit[ok1]
                best_prev1[t_ok] = p1_ok
                best_order[t_ok] = k
                best_agree[t_ok] = False

        # 2nd most recent strictly causal match: i-2 in sorted order
        if M > 2:
            eq2 = np.zeros(M, dtype=np.bool_)
            eq2[2:] = (h_s[2:] == h_s[:-2]) & gram_ok_s[2:] & gram_ok_s[:-2]
            m2_idx = np.flatnonzero(eq2)
            if m2_idx.size > 0:
                t2 = pos_s[m2_idx]
                p1_2 = pos_s[m2_idx - 1]
                p2_2 = pos_s[m2_idx - 2]
                nxt1_2 = ids[p1_2 + 1]
                nxt2_2 = ids[p2_2 + 1]
                ok2 = (
                    (doc_id[p2_2] == doc_id[t2])
                    & (doc_id[p1_2] == doc_id[t2])
                    & (~is_sep[p1_2 + 1])
                    & (~is_sep[p2_2 + 1])
                    & (nxt1_2 >= 0)
                    & (nxt1_2 < V)
                    & (nxt2_2 >= 0)
                    & (nxt2_2 < V)
                )
                if ok2.any():
                    t2_ok = t2[ok2]
                    n1_ok = nxt1_2[ok2]
                    n2_ok = nxt2_2[ok2]
                    ag = (n1_ok == n2_ok)
                    if ag.any():
                        best_agree[t2_ok[ag]] = True
                    diff = ~ag
                    if diff.any():
                        best_alt_tok[t2_ok[diff]] = n2_ok[diff]

        # Most recent <think> strictly causal match (for k >= 3)
        if k >= 3 and M > 1 and in_think.any():
            is_th_s = in_think[pos_s] & gram_ok_s
            if is_th_s.any():
                grp_start = np.zeros(M, dtype=np.int32)
                grp_start[1:] = np.where(h_s[1:] != h_s[:-1], np.arange(1, M, dtype=np.int32), 0)
                g_id = np.maximum.accumulate(grp_start)
                th_idx = np.where(is_th_s, np.arange(M, dtype=np.int32), -1)
                last_th = np.maximum.accumulate(th_idx)
                prev_th = np.empty(M, dtype=np.int32)
                prev_th[0] = -1
                prev_th[1:] = last_th[:-1]
                hit_th = (prev_th >= g_id) & gram_ok_s
                th_m = np.flatnonzero(hit_th)
                if th_m.size > 0:
                    t_th = pos_s[th_m]
                    p_th = pos_s[prev_th[th_m]]
                    nxt_th = ids[p_th + 1]
                    ok_th = (doc_id[p_th] == doc_id[t_th]) & (~is_sep[p_th + 1]) & (nxt_th >= 0) & (nxt_th < V)
                    if ok_th.any():
                        best_th_prev[t_th[ok_th]] = p_th[ok_th]
                        best_th_order[t_th[ok_th]] = k

    # Assemble 4 distinct candidate slots + 8 causal features
    has0 = best_prev1 >= 0
    s0 = np.full(T, -1, dtype=np.int32)
    s0[has0] = ids[best_prev1[has0] + 1]

    s1 = np.full(T, -1, dtype=np.int32)
    if has0.any():
        esc_cand = raw_to_esc[s0[has0]]
        esc_ok = (esc_cand >= 0) & (esc_cand != s0[has0])
        idx_h0 = np.flatnonzero(has0)
        s1[idx_h0[esc_ok]] = esc_cand[esc_ok]

    s2 = np.where((best_alt_tok >= 0) & (best_alt_tok != s0) & (best_alt_tok != s1), best_alt_tok, -1)

    has_th = best_th_prev >= 0
    th_tok = np.full(T, -1, dtype=np.int32)
    if has_th.any():
        th_tok[has_th] = ids[best_th_prev[has_th] + 1]
    s3 = np.where((th_tok >= 0) & (th_tok != s0) & (th_tok != s1) & (th_tok != s2), th_tok, -1)

    copy_ids[:, 0] = s0
    copy_ids[:, 1] = s1
    copy_ids[:, 2] = s2
    copy_ids[:, 3] = s3

    dist0 = np.zeros(T, dtype=np.float32)
    if has0.any():
        t_idx = np.arange(T, dtype=np.int32)
        dist0[has0] = np.log2(np.maximum(1, t_idx[has0] - best_prev1[has0]).astype(np.float32) + 1.0) / 15.0

    copy_feats[:, 0] = np.log2(best_order.astype(np.float32) + 1.0) / 4.5
    copy_feats[:, 1] = best_agree.astype(np.float32)
    copy_feats[:, 2] = dist0
    copy_feats[:, 3] = ((st & 1) != 0).astype(np.float32)
    copy_feats[:, 4] = ((st & 2) != 0).astype(np.float32)
    copy_feats[:, 5] = (s1 >= 0).astype(np.float32)
    copy_feats[:, 6] = (s2 >= 0).astype(np.float32)
    copy_feats[:, 7] = np.where(s3 >= 0, np.log2(best_th_order.astype(np.float32) + 1.0) / 4.5, 0.0)
    return copy_ids, copy_feats


# --------------------------------------------------------------------------- Math Helpers
def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w.float(), eps=eps).to(x.dtype)


def rope_tables(T: int, rope_dim: int, theta: float, device: torch.device):
    inv_freq = 1.0 / (theta ** (torch.arange(0, rope_dim, 2, device=device, dtype=torch.float32) / rope_dim))
    freqs = torch.outer(torch.arange(T, device=device, dtype=torch.float32), inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def apply_partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rope_dim: int) -> torch.Tensor:
    xr = x[..., :rope_dim].float()
    d = rope_dim // 2
    rot = torch.cat([-xr[..., d:], xr[..., :d]], dim=-1)
    xr_out = (xr * cos[:, None, :] + rot * sin[:, None, :]).to(x.dtype)
    if rope_dim == x.shape[-1]:
        return xr_out
    return torch.cat([xr_out, x[..., rope_dim:]], dim=-1)


def doc_boundaries_and_pos(ids_2d: torch.Tensor, eos_id: int = EOS_ID):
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
        return np.zeros(1, dtype=np.int32), 0, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=bool)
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


def _shift_k_nope_3lag(k_nope: torch.Tensor, doc_keep: torch.Tensor, lag_w: torch.Tensor,
                       k_tail: torch.Tensor = None):
    N, KV, dn = k_nope.shape
    dk1 = doc_keep.view(N, 1, 1)
    w = lag_w.to(k_nope.dtype)
    w0 = w[:, 0].view(1, KV, 1)
    w1 = w[:, 1].view(1, KV, 1)
    w2 = w[:, 2].view(1, KV, 1)
    w3 = w[:, 3].view(1, KV, 1)

    if k_tail is not None:
        pad = k_tail.to(k_nope.dtype)
        k1_raw = torch.cat([pad[2:3], k_nope[:-1]], dim=0) if N > 1 else pad[2:3]
        k1 = torch.where(dk1, k1_raw, torch.zeros_like(k_nope))
        dk_prev1 = torch.cat([torch.ones(1, dtype=torch.bool, device=doc_keep.device), doc_keep[:-1]], dim=0)
        dk2 = (doc_keep & dk_prev1).view(N, 1, 1)
        k2_raw = torch.cat([pad[1:3], k_nope[:-2]], dim=0) if N >= 2 else pad[1:1 + N]
        k2 = torch.where(dk2, k2_raw, torch.zeros_like(k_nope))
        dk_prev2 = (
            torch.cat([torch.ones(2, dtype=torch.bool, device=doc_keep.device), doc_keep[:-2]], dim=0)
            if N >= 2 else torch.ones(N, dtype=torch.bool, device=doc_keep.device)
        )
        dk3 = (doc_keep & dk_prev1 & dk_prev2).view(N, 1, 1)
        k3_raw = torch.cat([pad[0:3], k_nope[:-3]], dim=0) if N >= 3 else pad[0:N]
        k3 = torch.where(dk3, k3_raw, torch.zeros_like(k_nope))
    else:
        z1 = torch.zeros((1, KV, dn), dtype=k_nope.dtype, device=k_nope.device)
        k1 = torch.cat([z1, k_nope[:-1]], dim=0) if N > 1 else z1
        k1 = torch.where(dk1, k1, torch.zeros_like(k_nope))
        k2 = torch.cat([z1, k1[:-1]], dim=0) if N > 1 else z1
        k2 = torch.where(dk1, k2, torch.zeros_like(k_nope))
        k3 = torch.cat([z1, k2[:-1]], dim=0) if N > 1 else z1
        k3 = torch.where(dk1, k3, torch.zeros_like(k_nope))
    return w0 * k_nope + w1 * k1 + w2 * k2 + w3 * k3


def _varlen_sdpa_fallback(q, k, v, cu_seqlens, window: int):
    N, H, hd = q.shape
    KV = k.shape[1]
    out = torch.empty_like(q)
    rep = H // KV
    cu_list = cu_seqlens.tolist()
    for s_i in range(len(cu_list) - 1):
        a, b = cu_list[s_i], cu_list[s_i + 1]
        L = b - a
        if L <= 0:
            continue
        qs = q[a:b].transpose(0, 1).unsqueeze(0).float()
        ks = k[a:b].transpose(0, 1).unsqueeze(0).float()
        vs = v[a:b].transpose(0, 1).unsqueeze(0).float()
        if rep > 1:
            ks = ks.repeat_interleave(rep, dim=1)
            vs = vs.repeat_interleave(rep, dim=1)
        if window > 0 and L > window:
            idx = torch.arange(L, device=q.device)
            diff = idx[:, None] - idx[None, :]
            mask = (diff >= 0) & (diff <= window)
            os_ = F.scaled_dot_product_attention(qs, ks, vs, attn_mask=mask)
        else:
            os_ = F.scaled_dot_product_attention(qs, ks, vs, is_causal=True)
        out[a:b] = os_.squeeze(0).transpose(0, 1).to(q.dtype)
    return out


def _chunk_sdpa_fallback(q_cur, k_all, v_all, window: int):
    Lq, H, hd = q_cur.shape
    Lk, KV, _ = k_all.shape
    rep = H // KV
    qs = q_cur.transpose(0, 1).unsqueeze(0).float()
    ks = k_all.transpose(0, 1).unsqueeze(0).float()
    vs = v_all.transpose(0, 1).unsqueeze(0).float()
    if rep > 1:
        ks = ks.repeat_interleave(rep, dim=1)
        vs = vs.repeat_interleave(rep, dim=1)
    q_pos = torch.arange(Lk - Lq, Lk, device=q_cur.device)
    k_pos = torch.arange(Lk, device=q_cur.device)
    diff = q_pos[:, None] - k_pos[None, :]
    mask = (diff >= 0) & (diff <= window) if window > 0 else (diff >= 0)
    o = F.scaled_dot_product_attention(qs, ks, vs, attn_mask=mask)
    return o.squeeze(0).transpose(0, 1).to(q_cur.dtype)


# --------------------------------------------------------------------------- Compiled Block Primitives
def _block_pre_compiled(x, x0, ln, w_qkv, w_ve, w_veg, w_g, q_norm, k_norm, atom_q, atom_k,
                        lag_w, cos, sin, doc_keep, H: int, KV: int, hd: int, rope_dim: int, eps: float):
    N = x.shape[0]
    dt = x.dtype
    h = rms_norm(x, ln, eps)
    qkv = F.linear(h, w_qkv.to(dt))
    q = qkv[:, :H * hd].view(N, H, hd)
    k = qkv[:, H * hd:(H + KV) * hd].view(N, KV, hd)
    v = qkv[:, (H + KV) * hd:].view(N, KV, hd)

    ve = F.linear(x0, w_ve.to(dt)).view(N, KV, hd)
    veg = 2.0 * torch.sigmoid(F.linear(h, w_veg.to(dt)))
    v = v + veg.unsqueeze(-1).to(dt) * ve

    q = rms_norm(q, q_norm, eps)
    k = rms_norm(k, k_norm, eps)

    d_nope = hd - rope_dim
    if d_nope > 0:
        ve_nope = ve[..., rope_dim:]
        ve_q = ve_nope if H == KV else ve_nope.repeat_interleave(H // KV, dim=1)
        q_nope = q[..., rope_dim:] + atom_q.to(dt).view(1, H, 1) * ve_q
        k_nope = k[..., rope_dim:] + atom_k.to(dt).view(1, KV, 1) * ve_nope
        k_nope_s = _shift_k_nope_3lag(k_nope, doc_keep, lag_w, k_tail=None)
        q_rope = apply_partial_rope(q[..., :rope_dim], cos, sin, rope_dim)
        k_rope = apply_partial_rope(k[..., :rope_dim], cos, sin, rope_dim)
        q = torch.cat([q_rope, q_nope], dim=-1)
        k = torch.cat([k_rope, k_nope_s], dim=-1)
    else:
        q = apply_partial_rope(q, cos, sin, rope_dim)
        k = apply_partial_rope(k, cos, sin, rope_dim)

    g_attn = 2.0 * torch.sigmoid(F.linear(h, w_g.to(dt)))
    return q, k, v, g_attn


def _block_post_shared_router(x, o, g_attn, w_o, mlp_norm, w_gu_sh, w_down_sh,
                              w_router, expert_bias, top_k: int, eps: float):
    N = x.shape[0]
    dt = x.dtype
    o_gated = (o * g_attn.unsqueeze(-1).to(dt)).reshape(N, -1)
    x = x + F.linear(o_gated, w_o.to(dt))
    hm = rms_norm(x, mlp_norm, eps)
    # Shared dense SwiGLU expert (100% active on every token)
    gu_sh = F.linear(hm, w_gu_sh.to(dt))
    g, u = gu_sh.chunk(2, dim=-1)
    m_sh = F.linear(F.silu(g) * u, w_down_sh.to(dt))
    x_sh = x + m_sh
    # DeepSeek-V3 sigmoid affinity routing with aux-loss-free bias
    scores = torch.sigmoid(F.linear(hm, w_router.to(dt)).float())
    biased = scores + expert_bias.unsqueeze(0)
    _, top_idx = torch.topk(biased, k=top_k, dim=-1)
    top_w = scores.gather(-1, top_idx)
    top_w = top_w / (top_w.sum(dim=-1, keepdim=True) + 1e-6)
    return x_sh, hm, top_idx, top_w


def _swiglu_act(gu: torch.Tensor) -> torch.Tensor:
    g, u = gu.chunk(2, dim=-1)
    return F.silu(g) * u


_PRE_FN = _block_pre_compiled
_POST_SH_FN = _block_post_shared_router
_SWIGLU_FN = _swiglu_act


def compile_blocks(**kw):
    global _PRE_FN, _POST_SH_FN, _SWIGLU_FN
    _PRE_FN = torch.compile(_block_pre_compiled, **kw)
    _POST_SH_FN = torch.compile(_block_post_shared_router, **kw)
    _SWIGLU_FN = torch.compile(_swiglu_act, **kw)


def _moe_routed_dispatch(hm: torch.Tensor, top_idx: torch.Tensor, top_w: torch.Tensor,
                         experts_gu: nn.ModuleList, experts_down: nn.ModuleList,
                         num_experts: int, top_k: int):
    """Deterministic zero-atomic dropless MoE dispatch (`index_copy_` instead of `index_add_`)."""
    N, D = hm.shape
    dt = hm.dtype
    flat_e = top_idx.reshape(-1)  # [N * top_k]
    order = torch.argsort(flat_e, stable=True)
    counts_t = torch.bincount(flat_e, minlength=num_experts)
    counts = counts_t.tolist()
    tok_idx = torch.div(order, top_k, rounding_mode="floor")
    x_sorted = hm.index_select(0, tok_idx)
    out_sorted = torch.empty_like(x_sorted)
    off = 0
    for e_i in range(num_experts):
        c = counts[e_i]
        if c > 0:
            xs = x_sorted[off:off + c]
            gu = F.linear(xs, experts_gu[e_i].weight.to(dt))
            out_sorted[off:off + c] = F.linear(_SWIGLU_FN(gu), experts_down[e_i].weight.to(dt))
            off += c
    out_unsorted = torch.empty_like(out_sorted)
    out_unsorted.index_copy_(0, order, out_sorted)
    out = (out_unsorted.view(N, top_k, D) * top_w.to(dt).unsqueeze(-1)).sum(dim=1)
    return out, counts_t.detach()


# --------------------------------------------------------------------------- CopyFormer-MoE Block & Model
class CopyFormerMoEBlock(nn.Module):
    def __init__(self, c: dict, layer_idx: int, window: int):
        super().__init__()
        D = int(c["hidden"])
        I_sh = int(c["inter_shared"])
        I_ex = int(c["inter_exp"])
        E = int(c["num_experts"])
        K = int(c["top_k"])
        H = int(c["heads"])
        KV = int(c["kv_heads"])
        hd = int(c["head_dim"])
        self.D, self.I_sh, self.I_ex, self.E, self.K = D, I_sh, I_ex, E, K
        self.H, self.KV, self.hd = H, KV, hd
        self.rope_dim = int(c.get("rope_dim", hd // 2))
        self.eps = float(c["eps"])
        self.layer_idx = int(layer_idx)
        self.window = int(window)

        self.input_norm = nn.Parameter(torch.ones(D))
        self.mlp_norm = nn.Parameter(torch.ones(D))
        self.q_norm = nn.Parameter(torch.ones(hd))
        self.k_norm = nn.Parameter(torch.ones(hd))

        self.w_qkv = nn.Linear(D, (H + 2 * KV) * hd, bias=False)
        self.w_ve = nn.Linear(D, KV * hd, bias=False)
        self.w_veg = nn.Linear(D, KV, bias=False)
        self.w_g = nn.Linear(D, H, bias=False)
        self.w_o = nn.Linear(H * hd, D, bias=False)

        # Shared dense SwiGLU expert (100% active)
        self.w_gu_sh = nn.Linear(D, 2 * I_sh, bias=False)
        self.w_down_sh = nn.Linear(I_sh, D, bias=False)

        # Routed Sparse MoE (E=8 experts, top_k=2, DeepSeek-V3 aux-loss-free bias)
        self.router = nn.Linear(D, E, bias=False)
        self.register_buffer("expert_bias", torch.zeros(E, dtype=torch.float32))
        self.experts_gu = nn.ModuleList([nn.Linear(D, 2 * I_ex, bias=False) for _ in range(E)])
        self.experts_down = nn.ModuleList([nn.Linear(I_ex, D, bias=False) for _ in range(E)])
        self._last_counts = None

        atom_init = float(c.get("atom_init", 0.25))
        self.atom_q = nn.Parameter(torch.full((H,), atom_init))
        self.atom_k = nn.Parameter(torch.full((KV,), atom_init))
        self.lag_w = nn.Parameter(torch.zeros(KV, 4))

        self.lam_r = nn.Parameter(torch.ones(1))
        self.lam_0 = nn.Parameter(torch.zeros(1))

    def forward(self, x, x0, cos, sin, doc_keep, cu_seqlens, max_seqlen):
        dt = x.dtype
        x = self.lam_r.to(dt) * x + self.lam_0.to(dt) * x0
        q, k, v, g_attn = _PRE_FN(
            x, x0, self.input_norm, self.w_qkv.weight, self.w_ve.weight, self.w_veg.weight, self.w_g.weight,
            self.q_norm, self.k_norm, self.atom_q, self.atom_k, self.lag_w,
            cos, sin, doc_keep, self.H, self.KV, self.hd, self.rope_dim, self.eps,
        )
        if q.is_cuda:
            win = (self.window, 0) if self.window > 0 else (-1, -1)
            kw = {"causal": True}
            if win[0] > 0 and _fa3_fn_supports("flash_attn_varlen_func", "window_size"):
                kw["window_size"] = win
            o = fa3().flash_attn_varlen_func(q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, **kw)
            if isinstance(o, tuple):
                o = o[0]
        else:
            o = _varlen_sdpa_fallback(q, k, v, cu_seqlens, self.window)

        x_sh, hm, top_idx, top_w = _POST_SH_FN(
            x, o, g_attn, self.w_o.weight, self.mlp_norm, self.w_gu_sh.weight, self.w_down_sh.weight,
            self.router.weight, self.expert_bias, self.K, self.eps,
        )
        m_routed, counts_t = _moe_routed_dispatch(
            hm, top_idx, top_w, self.experts_gu, self.experts_down, self.E, self.K
        )
        if self.training:
            self._last_counts = counts_t
        return x_sh + m_routed

    def forward_chunk(self, x, x0, cos, sin, doc_keep, kv_cache: dict):
        """Exact chunked KV-cached forward supporting live autograd through the current chunk (`[C, D]`)."""
        dt = x.dtype
        N = x.shape[0]
        x = self.lam_r.to(dt) * x + self.lam_0.to(dt) * x0
        h = rms_norm(x, self.input_norm, self.eps)
        qkv = F.linear(h, self.w_qkv.weight.to(dt))
        q = qkv[:, :self.H * self.hd].view(N, self.H, self.hd)
        k = qkv[:, self.H * self.hd:(self.H + self.KV) * self.hd].view(N, self.KV, self.hd)
        v = qkv[:, (self.H + self.KV) * self.hd:].view(N, self.KV, self.hd)

        ve = F.linear(x0, self.w_ve.weight.to(dt)).view(N, self.KV, self.hd)
        veg = 2.0 * torch.sigmoid(F.linear(h, self.w_veg.weight.to(dt)))
        v = v + veg.unsqueeze(-1).to(dt) * ve

        q = rms_norm(q, self.q_norm, self.eps)
        k = rms_norm(k, self.k_norm, self.eps)

        d_nope = self.hd - self.rope_dim
        k_tail_prev = kv_cache.get("k_tail")
        if d_nope > 0:
            ve_nope = ve[..., self.rope_dim:]
            ve_q = ve_nope if self.H == self.KV else ve_nope.repeat_interleave(self.H // self.KV, dim=1)
            q_nope = q[..., self.rope_dim:] + self.atom_q.to(dt).view(1, self.H, 1) * ve_q
            k_nope = k[..., self.rope_dim:] + self.atom_k.to(dt).view(1, self.KV, 1) * ve_nope
            k_nope_s = _shift_k_nope_3lag(k_nope, doc_keep, self.lag_w, k_tail=k_tail_prev)
            k_n_det = k_nope.detach()
            if k_tail_prev is not None:
                k_comb = torch.cat([k_tail_prev, k_n_det], dim=0)
            else:
                z3 = torch.zeros((3, self.KV, d_nope), dtype=k_n_det.dtype, device=k_n_det.device)
                k_comb = torch.cat([z3, k_n_det], dim=0)
            new_k_tail = k_comb[-3:].contiguous()
            q_rope = apply_partial_rope(q[..., :self.rope_dim], cos, sin, self.rope_dim)
            k_rope = apply_partial_rope(k[..., :self.rope_dim], cos, sin, self.rope_dim)
            q = torch.cat([q_rope, q_nope], dim=-1)
            k = torch.cat([k_rope, k_nope_s], dim=-1)
        else:
            new_k_tail = None
            q = apply_partial_rope(q, cos, sin, self.rope_dim)
            k = apply_partial_rope(k, cos, sin, self.rope_dim)

        g_attn = 2.0 * torch.sigmoid(F.linear(h, self.w_g.weight.to(dt)))

        k_prev = kv_cache.get("k")
        v_prev = kv_cache.get("v")
        if k_prev is not None and k_prev.shape[0] > 0:
            k_all = torch.cat([k_prev, k], dim=0).contiguous()
            v_all = torch.cat([v_prev, v], dim=0).contiguous()
        else:
            k_all = k.contiguous()
            v_all = v.contiguous()

        if q.is_cuda:
            win = (self.window, 0) if self.window > 0 else (-1, -1)
            kw = {"causal": True}
            if win[0] > 0 and _fa3_fn_supports("flash_attn_func", "window_size"):
                kw["window_size"] = win
            o = fa3().flash_attn_func(q.contiguous().unsqueeze(0), k_all.unsqueeze(0), v_all.unsqueeze(0), **kw)
            if isinstance(o, tuple):
                o = o[0]
            o = o.squeeze(0)
        else:
            o = _chunk_sdpa_fallback(q, k_all, v_all, self.window)

        k_next = k_all.detach()
        v_next = v_all.detach()
        if self.window > 0 and k_next.shape[0] > self.window:
            k_next = k_next[-self.window:].contiguous()
            v_next = v_next[-self.window:].contiguous()
        kv_cache["k"] = k_next
        kv_cache["v"] = v_next
        kv_cache["k_tail"] = new_k_tail

        o_gated = (o * g_attn.unsqueeze(-1).to(dt)).reshape(N, -1)
        x = x + F.linear(o_gated, self.w_o.weight.to(dt))
        hm = rms_norm(x, self.mlp_norm, self.eps)
        gu_sh = F.linear(hm, self.w_gu_sh.weight.to(dt))
        g_s, u_s = gu_sh.chunk(2, dim=-1)
        m_sh = F.linear(F.silu(g_s) * u_s, self.w_down_sh.weight.to(dt))
        x_sh = x + m_sh

        scores = torch.sigmoid(F.linear(hm, self.router.weight.to(dt)).float())
        biased = scores + self.expert_bias.unsqueeze(0)
        _, top_idx = torch.topk(biased, k=self.K, dim=-1)
        top_w = scores.gather(-1, top_idx)
        top_w = top_w / (top_w.sum(dim=-1, keepdim=True) + 1e-6)
        m_routed, _ = _moe_routed_dispatch(
            hm, top_idx, top_w, self.experts_gu, self.experts_down, self.E, self.K
        )
        return x_sh + m_routed


class CopyFormerMoE(nn.Module):
    def __init__(self, c: dict = CONFIG):
        super().__init__()
        self.c = dict(c)
        D = int(self.c["hidden"])
        L = int(self.c["layers"])
        V = int(self.c["vocab"])
        win_sched = list(self.c.get("window_schedule", (1024, 2048, 4096, -1)))
        self.layer_windows = [
            -1 if (l_i == L - 1 or int(win_sched[l_i % len(win_sched)]) < 0)
            else int(win_sched[l_i % len(win_sched)])
            for l_i in range(L)
        ]
        self.embed = nn.Embedding(V, D)
        self.use_suffix_copy = bool(self.c.get("use_suffix_copy", True))
        self.copy_bias_cap = float(self.c.get("copy_bias_cap", 24.0))
        if self.use_suffix_copy:
            self.copy_in_fc1 = nn.Linear(2 * D + N_COPY_FEATS, 256, bias=True)
            self.copy_in_fc2 = nn.Linear(256, D, bias=False)
            self.copy_head_fc1 = nn.Linear(D + N_COPY_FEATS, 128, bias=True)
            self.copy_head_fc2 = nn.Linear(128, N_COPY_SLOTS, bias=True)
        self.layers = nn.ModuleList([CopyFormerMoEBlock(self.c, l_i, self.layer_windows[l_i]) for l_i in range(L)])
        self.unet_skips = bool(self.c.get("unet_skips", True))
        self.n_half = L // 2
        if self.unet_skips and self.n_half > 0:
            self.skip_weights = nn.Parameter(torch.zeros(self.n_half))
        else:
            self.skip_weights = None
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, V, bias=False)

    @torch.no_grad()
    def init_weights(self, seed: int):
        dev = self.embed.weight.device
        g = torch.Generator(device=dev).manual_seed(seed)

        def tn(shape, scale: float):
            t = torch.empty(shape, device=dev, dtype=torch.float32)
            nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)
            return t * scale

        D = int(self.c["hidden"])
        L = int(self.c["layers"])
        z = tn(self.embed.weight.shape, 1.0)
        self.embed.weight.copy_(z / math.sqrt(D))
        self.lm_head.weight.copy_(tn(self.lm_head.weight.shape, 1.0 / math.sqrt(D)))

        if self.use_suffix_copy:
            self.copy_in_fc1.weight.copy_(tn(self.copy_in_fc1.weight.shape, 1.0 / math.sqrt(2 * D + N_COPY_FEATS)))
            self.copy_in_fc1.bias.zero_()
            self.copy_in_fc2.weight.zero_()
            self.copy_head_fc1.weight.copy_(tn(self.copy_head_fc1.weight.shape, 1.0 / math.sqrt(D + N_COPY_FEATS)))
            self.copy_head_fc1.bias.zero_()
            self.copy_head_fc2.weight.zero_()
            self.copy_head_fc2.bias.zero_()

        out_scale = 1.0 / math.sqrt(2.0 * L)
        for blk in self.layers:
            blk.input_norm.fill_(1.0)
            blk.mlp_norm.fill_(1.0)
            blk.q_norm.fill_(1.0)
            blk.k_norm.fill_(1.0)
            blk.w_qkv.weight.copy_(tn(blk.w_qkv.weight.shape, 1.0 / math.sqrt(D)))
            blk.w_ve.weight.copy_(tn(blk.w_ve.weight.shape, 0.25 / math.sqrt(D)))
            blk.w_veg.weight.zero_()
            blk.w_g.weight.zero_()
            blk.w_o.weight.copy_(tn(blk.w_o.weight.shape, out_scale / math.sqrt(blk.w_o.weight.shape[1])))

            blk.w_gu_sh.weight.copy_(tn(blk.w_gu_sh.weight.shape, 1.0 / math.sqrt(D)))
            blk.w_down_sh.weight.copy_(tn(blk.w_down_sh.weight.shape, (0.7 * out_scale) / math.sqrt(blk.I_sh)))

            blk.router.weight.copy_(tn(blk.router.weight.shape, 0.1 / math.sqrt(D)))
            blk.expert_bias.zero_()
            for e_i in range(blk.E):
                blk.experts_gu[e_i].weight.copy_(tn(blk.experts_gu[e_i].weight.shape, 1.0 / math.sqrt(D)))
                blk.experts_down[e_i].weight.copy_(
                    tn(blk.experts_down[e_i].weight.shape, (0.7 * out_scale) / math.sqrt(blk.I_ex))
                )

            blk.atom_q.fill_(float(self.c.get("atom_init", 0.25)))
            blk.atom_k.fill_(float(self.c.get("atom_init", 0.25)))
            blk.lam_r.fill_(1.0)
            blk.lam_0.fill_(0.0)
            blk.lag_w.zero_()
            kv = blk.KV
            half = kv // 2
            for h_i in range(kv):
                if h_i < half:
                    blk.lag_w[h_i, 0] = 1.0
                else:
                    r = (h_i - half) % 3
                    if r == 0:
                        blk.lag_w[h_i, 0], blk.lag_w[h_i, 1] = 0.20, 0.80
                    elif r == 1:
                        blk.lag_w[h_i, 0], blk.lag_w[h_i, 1], blk.lag_w[h_i, 2] = 0.15, 0.25, 0.60
                    else:
                        blk.lag_w[h_i, 0], blk.lag_w[h_i, 1], blk.lag_w[h_i, 2], blk.lag_w[h_i, 3] = 0.10, 0.15, 0.25, 0.50
        if self.skip_weights is not None:
            self.skip_weights.zero_()
        self.norm.fill_(1.0)

    def _embed_with_copy(self, ids: torch.Tensor, copy_ids: torch.Tensor = None,
                         copy_feats: torch.Tensor = None) -> torch.Tensor:
        act_dt = torch.bfloat16 if ids.is_cuda else torch.float32
        x0 = self.embed(ids).to(act_dt)
        if self.use_suffix_copy and copy_ids is not None and copy_feats is not None:
            ci0 = copy_ids[:, 0]
            ci1 = copy_ids[:, 1]
            v0 = (ci0 >= 0).unsqueeze(-1).to(act_dt)
            v1 = (ci1 >= 0).unsqueeze(-1).to(act_dt)
            e0 = self.embed(ci0.clamp(min=0)).to(act_dt) * v0
            e1 = self.embed(ci1.clamp(min=0)).to(act_dt) * v1
            inp = torch.cat([e0, e1, copy_feats.to(act_dt)], dim=-1)
            h_in = F.silu(F.linear(inp, self.copy_in_fc1.weight.to(act_dt), self.copy_in_fc1.bias.to(act_dt)))
            x0 = x0 + F.linear(h_in, self.copy_in_fc2.weight.to(act_dt))
        return x0

    def compute_copy_bias(self, h: torch.Tensor, copy_feats: torch.Tensor) -> torch.Tensor:
        if not self.use_suffix_copy or copy_feats is None:
            return None
        dt = h.dtype
        inp = torch.cat([h, copy_feats.to(dt)], dim=-1)
        z = F.silu(F.linear(inp, self.copy_head_fc1.weight.to(dt), self.copy_head_fc1.bias.to(dt)))
        raw = F.linear(z, self.copy_head_fc2.weight.to(dt), self.copy_head_fc2.bias.to(dt)).float()
        cap = self.copy_bias_cap
        return cap * torch.tanh(raw / cap)

    def hidden(self, ids: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
               doc_keep: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int,
               copy_ids: torch.Tensor = None, copy_feats: torch.Tensor = None) -> torch.Tensor:
        x0 = self._embed_with_copy(ids, copy_ids, copy_feats)
        act_dt = x0.dtype
        x = x0
        enc = []
        L = len(self.layers)
        nh = self.n_half
        for l_i, blk in enumerate(self.layers):
            if self.unet_skips and l_i >= nh and self.skip_weights is not None:
                sw = self.skip_weights[l_i - nh].to(act_dt)
                x = x + sw * enc[L - 1 - l_i]
            x = blk(x, x0, cos, sin, doc_keep, cu_seqlens, max_seqlen)
            if self.unet_skips and l_i < nh:
                enc.append(x)
        return rms_norm(x, self.norm, float(self.c["eps"]))

    def hidden_chunk(self, ids_c: torch.Tensor, cos_c: torch.Tensor, sin_c: torch.Tensor,
                     doc_keep_c: torch.Tensor, caches: list,
                     copy_ids_c: torch.Tensor = None, copy_feats_c: torch.Tensor = None) -> torch.Tensor:
        x0 = self._embed_with_copy(ids_c, copy_ids_c, copy_feats_c)
        act_dt = x0.dtype
        x = x0
        enc = []
        L = len(self.layers)
        nh = self.n_half
        for l_i, blk in enumerate(self.layers):
            if self.unet_skips and l_i >= nh and self.skip_weights is not None:
                sw = self.skip_weights[l_i - nh].to(act_dt)
                x = x + sw * enc[L - 1 - l_i]
            x = blk.forward_chunk(x, x0, cos_c, sin_c, doc_keep_c, caches[l_i])
            if self.unet_skips and l_i < nh:
                enc.append(x)
        return rms_norm(x, self.norm, float(self.c["eps"]))


def apply_copy_bias_logits(logits: torch.Tensor, copy_ids: torch.Tensor,
                           copy_bias: torch.Tensor) -> torch.Tensor:
    """Out-of-place differentiable scatter-add of copy_bias [N, 4] onto logits [N, V] at valid copy_ids >= 0."""
    if copy_ids is None or copy_bias is None:
        return logits
    valid = copy_ids >= 0
    ci_safe = copy_ids.clamp(min=0).long()
    cb_masked = torch.where(valid, copy_bias.to(logits.dtype), torch.zeros_like(copy_bias, dtype=logits.dtype))
    return logits.scatter_add(1, ci_safe, cb_masked)


@torch.no_grad()
def update_moe_biases(model: CopyFormerMoE, world: int = 1, gamma: float = 0.002) -> float:
    """DeepSeek-V3 auxiliary-loss-free load balancing update synchronized across all DDP ranks."""
    import torch.distributed as dist

    counts_list = []
    blks = []
    for blk in model.layers:
        if blk._last_counts is not None:
            counts_list.append(blk._last_counts.float())
            blks.append(blk)
    if not blks:
        return 1.0
    c_mat = torch.stack(counts_list, dim=0)  # [L, E]
    if world > 1:
        dist.all_reduce(c_mat, op=dist.ReduceOp.SUM)
    avg = c_mat.mean(dim=-1, keepdim=True).clamp(min=1.0)
    err = avg - c_mat
    delta = torch.sign(err) * float(gamma)
    for i, blk in enumerate(blks):
        blk.expert_bias.add_(delta[i]).clamp_(-2.0, 2.0)
        blk._last_counts = None
    imb = float((c_mat.max(dim=-1).values / avg.squeeze(-1)).mean().item())
    return imb


# --------------------------------------------------------------------------- Causal Continuous Cache (Pointer-Sentinel)
def apply_continuous_cache(
    logits: torch.Tensor,
    h_out: torch.Tensor,
    ids_1d: torch.Tensor,
    doc_ids: torch.Tensor,
    cache_cfg: dict,
    role_w: torch.Tensor = None,
) -> torch.Tensor:
    """Strictly causal within-window Pointer-Sentinel Continuous Cache."""
    if not cache_cfg or not cache_cfg.get("enabled", False):
        return logits
    theta = float(cache_cfg.get("theta", 12.0))
    s0 = float(cache_cfg.get("s0", 11.5))
    decay = float(cache_cfg.get("decay", 0.0))
    max_lam = float(cache_cfg.get("max_lam", 0.65))
    if theta <= 0.0 or max_lam <= 0.0:
        return logits

    T, V = logits.shape
    if T <= 2:
        return logits
    dev = logits.device
    u = F.normalize(h_out.float(), dim=-1)
    u_k = u[:-1]
    tgt_k = ids_1d[1:]
    doc_k = doc_ids[:-1]
    if role_w is not None:
        valid_k = role_w[1:] > 0.0
    else:
        valid_k = torch.ones(T - 1, dtype=torch.bool, device=dev)

    out = logits.clone()
    Q = 512
    idx_all = torch.arange(T - 1, device=dev)
    for a in range(1, T, Q):
        b = min(T, a + Q)
        m = b - a
        K = b - 1
        uq = u[a:b]
        uk = u_k[:K]
        sim = torch.mm(uq, uk.t()) * theta
        q_pos = torch.arange(a, b, device=dev)[:, None]
        k_pos = idx_all[:K][None, :]
        dist_qk = q_pos - k_pos
        valid = (dist_qk > 0) & (doc_ids[a:b, None] == doc_k[:K][None, :]) & valid_k[:K][None, :]
        if decay > 0.0:
            sim = sim - decay * dist_qk.clamp(min=0).float()
        sim = sim.masked_fill(~valid, -1e9)

        s_max = torch.maximum(sim.max(dim=-1, keepdim=True).values, torch.full((m, 1), s0, device=dev))
        exp_k = torch.exp(sim - s_max) * valid.float()
        exp_s0 = torch.exp(s0 - s_max)
        denom = exp_k.sum(dim=-1, keepdim=True) + exp_s0
        p_copy_tot = (1.0 - exp_s0 / denom).clamp(max=max_lam)
        k_sum = exp_k.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        w_k = exp_k * (p_copy_tot / k_sum)

        p_lm = torch.softmax(logits[a:b].float(), dim=-1)
        p_mix = p_lm * (1.0 - p_copy_tot)
        p_mix.scatter_add_(1, tgt_k[:K].unsqueeze(0).expand(m, K), w_k)
        out[a:b] = torch.log(p_mix.clamp(min=1e-30))
    return out


# --------------------------------------------------------------------------- Full-Model Causal KV-Cached Dynamic Eval
def _select_tta_params(model: CopyFormerMoE, scope: str):
    """Returns list of `(name, param)` to adapt during causal chunked TTA."""
    named = []
    L = len(model.layers)
    if scope == "head_copy_only":
        named.append(("lm_head.weight", model.lm_head.weight))
        if model.use_suffix_copy:
            named.append(("copy_head_fc1.weight", model.copy_head_fc1.weight))
            named.append(("copy_head_fc2.weight", model.copy_head_fc2.weight))
    elif scope == "top_half_shared_copy_head":
        for l_i in range(L // 2, L):
            blk = model.layers[l_i]
            for nm in ("w_gu_sh", "w_down_sh", "w_o", "w_ve"):
                named.append((f"layers.{l_i}.{nm}.weight", getattr(blk, nm).weight))
        named.append(("lm_head.weight", model.lm_head.weight))
        if model.use_suffix_copy:
            named.append(("copy_head_fc1.weight", model.copy_head_fc1.weight))
            named.append(("copy_head_fc2.weight", model.copy_head_fc2.weight))
    elif scope == "shared_vo_copy_head":
        for l_i, blk in enumerate(model.layers):
            for nm in ("w_gu_sh", "w_down_sh", "w_o", "w_ve"):
                named.append((f"layers.{l_i}.{nm}.weight", getattr(blk, nm).weight))
        named.append(("lm_head.weight", model.lm_head.weight))
        if model.use_suffix_copy:
            named.append(("copy_head_fc1.weight", model.copy_head_fc1.weight))
            named.append(("copy_head_fc2.weight", model.copy_head_fc2.weight))
    elif scope == "all_linear":
        for l_i, blk in enumerate(model.layers):
            for nm in ("w_qkv", "w_ve", "w_o", "w_gu_sh", "w_down_sh"):
                named.append((f"layers.{l_i}.{nm}.weight", getattr(blk, nm).weight))
            for e_i in range(blk.E):
                named.append((f"layers.{l_i}.experts_gu.{e_i}.weight", blk.experts_gu[e_i].weight))
                named.append((f"layers.{l_i}.experts_down.{e_i}.weight", blk.experts_down[e_i].weight))
        named.append(("lm_head.weight", model.lm_head.weight))
        if model.use_suffix_copy:
            named.append(("copy_head_fc1.weight", model.copy_head_fc1.weight))
            named.append(("copy_head_fc2.weight", model.copy_head_fc2.weight))
    return named


def _precompute_chunk_sched(w_np: np.ndarray, reset_np: np.ndarray, T: int, chunk: int):
    sched = []
    for a in range(0, T, chunk):
        b = min(a + chunk, T)
        if b >= T:
            sched.append((a, b, False, 0, 0.0, False))
            continue
        r_sl = reset_np[a + 1:b + 1]
        has_rst = bool(r_sl.any())
        rst_pos = int(np.flatnonzero(r_sl)[-1]) + 1 if has_rst else 0
        w_sl = w_np[a + 1 + rst_pos:b + 1]
        m = b - a
        w_sum = float(w_sl.sum()) if len(w_sl) > 0 else 0.0
        eff_gate = w_sum / float(max(1, m))
        do_upd = w_sum > 1e-6
        sched.append((a, b, has_rst, rst_pos, eff_gate, do_upd))
    return sched


def run_causal_chunked_tta(
    model: CopyFormerMoE,
    ids_1d: torch.Tensor,
    pos_ids: torch.Tensor,
    doc_keep: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    w_np: np.ndarray,
    reset_np: np.ndarray,
    tta_cfg: dict,
    rms_prior: dict = None,
    copy_ids_t: torch.Tensor = None,
    copy_feats_t: torch.Tensor = None,
):
    """Strictly causal Full-Model Chunked KV-Cached Dynamic Evaluation (Krause-RMS + Spring Decay).
    Guaranteed zero mutation of saved model weights (`restored in finally`) and strict causality.
    """
    T = ids_1d.shape[0]
    dev = ids_1d.device
    V = int(model.c["vocab"])
    D = int(model.c["hidden"])
    act_dt = torch.bfloat16 if dev.type == "cuda" else torch.float32

    scope = str(tta_cfg.get("scope", "shared_vo_copy_head"))
    chunk = max(64, int(tta_cfg.get("chunk", 512)))
    lr = float(tta_cfg.get("lr", 0.0))
    head_lr_mult = float(tta_cfg.get("head_lr_mult", 1.5))
    decay = float(tta_cfg.get("decay", 0.02))
    eps_rms = float(tta_cfg.get("eps_rms", 1e-5))
    sat_alpha = float(tta_cfg.get("sat_alpha", 2.0))
    clip_rel = float(tta_cfg.get("clip_rel", 0.15))

    named_params = _select_tta_params(model, scope)
    if lr <= 0.0 or not named_params or T <= chunk:
        with torch.no_grad():
            cu, mx, _, _ = doc_boundaries_and_pos(ids_1d.unsqueeze(0), eos_id=int(model.c["eos_id"]))
            cos = rope_cos.index_select(0, pos_ids)
            sin = rope_sin.index_select(0, pos_ids)
            h = model.hidden(ids_1d, cos, sin, doc_keep, cu, mx, copy_ids_t, copy_feats_t)
            W = model.lm_head.weight.to(h.dtype)
            cb_all = model.compute_copy_bias(h, copy_feats_t) if model.use_suffix_copy else None
            out = torch.empty((T, V), dtype=torch.float32, device=dev)
            for i in range(0, T, 4096):
                e_i = min(T, i + 4096)
                lg = (h[i:e_i] @ W.t()).float()
                if cb_all is not None and copy_ids_t is not None:
                    lg = apply_copy_bias_logits(lg, copy_ids_t[i:e_i], cb_all[i:e_i])
                out[i:e_i] = lg
            return out, h

    orig_req = {p: p.requires_grad for p in model.parameters()}
    for p in model.parameters():
        p.requires_grad_(False)

    saved_w0 = []
    deltas = []
    v_glob = []
    v_loc = []
    p_lrs = []
    w0_norms = []
    for name, p in named_params:
        p.requires_grad_(True)
        w0 = p.detach().float().clone()
        saved_w0.append((p, p.detach().clone(), w0))
        deltas.append(torch.zeros_like(w0))
        if rms_prior is not None and name in rms_prior:
            vg = rms_prior[name].to(device=dev, dtype=torch.float32)
            if vg.ndim == 1:
                vg = vg.unsqueeze(-1)
        else:
            vg = torch.full((w0.shape[0], 1), 1e-4, dtype=torch.float32, device=dev)
        v_glob.append(vg)
        v_loc.append(torch.zeros((w0.shape[0], 1), dtype=torch.float32, device=dev))
        is_fast_head = (name == "lm_head.weight" or name.startswith("copy_head_"))
        p_lrs.append(lr * head_lr_mult if is_fast_head else lr)
        min_n = 0.05 if name.startswith("copy_head_") else 1e-6
        w0_norms.append(w0.norm(dim=-1, keepdim=True).clamp(min=min_n))

    sched = _precompute_chunk_sched(w_np, reset_np, T, chunk)
    w_tgt = torch.from_numpy(w_np).to(device=dev, dtype=torch.float32)
    out = torch.empty((T, V), dtype=torch.float32, device=dev)
    h_all = torch.empty((T, D), dtype=act_dt, device=dev)
    caches = [{} for _ in range(len(model.layers))]

    try:
        with torch.enable_grad():
            for a, b, has_rst, rst_pos, eff_gate, do_upd in sched:
                ids_c = ids_1d[a:b]
                pos_c = pos_ids[a:b]
                dk_c = doc_keep[a:b]
                cos_c = rope_cos.index_select(0, pos_c)
                sin_c = rope_sin.index_select(0, pos_c)
                ci_c = copy_ids_t[a:b] if copy_ids_t is not None else None
                cf_c = copy_feats_t[a:b] if copy_feats_t is not None else None

                if a > 0 and not bool(dk_c[0].item()):
                    for c_d in caches:
                        c_d.clear()

                h_c = model.hidden_chunk(ids_c, cos_c, sin_c, dk_c, caches, ci_c, cf_c)
                h_all[a:b] = h_c.detach()
                logits_c = F.linear(h_c, model.lm_head.weight.to(h_c.dtype)).float()
                if model.use_suffix_copy and ci_c is not None and cf_c is not None:
                    cb_c = model.compute_copy_bias(h_c, cf_c)
                    logits_c = apply_copy_bias_logits(logits_c, ci_c, cb_c)
                out[a:b] = logits_c.detach()

                if b >= T:
                    break

                if has_rst:
                    for d_t, vl in zip(deltas, v_loc):
                        d_t.zero_()
                        vl.zero_()
                    for p, p_orig, _ in saved_w0:
                        p.data.copy_(p_orig)
                    for c_d in caches:
                        c_d.clear()
                    if not do_upd:
                        continue

                if not do_upd:
                    continue

                tgt_c = ids_1d[a + 1:b + 1]
                wc = w_tgt[a + 1:b + 1]
                if rst_pos > 0:
                    wc = wc.clone()
                    wc[:rst_pos] = 0.0
                w_denom = wc.sum().clamp(min=8.0)
                nll_c = F.cross_entropy(logits_c, tgt_c, reduction="none")
                loss = (nll_c * wc).sum() / w_denom

                for _, p in named_params:
                    p.grad = None
                loss.backward()

                dec_f = max(0.0, 1.0 - decay * eff_gate)
                with torch.no_grad():
                    for idx_p, (name, p) in enumerate(named_params):
                        g = p.grad
                        if g is None:
                            continue
                        gf = g.float()
                        g2_row = gf.square().mean(dim=-1, keepdim=True)
                        v_loc[idx_p].add_(g2_row)
                        denom_rms = torch.sqrt(v_glob[idx_p] + sat_alpha * v_loc[idx_p] + eps_rms)
                        step = gf / denom_rms
                        step_norm = step.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                        max_step = 0.05 * w0_norms[idx_p]
                        step = step * torch.clamp(max_step / (p_lrs[idx_p] * step_norm + 1e-12), max=1.0)

                        d_t = deltas[idx_p]
                        d_t.mul_(dec_f).add_(step, alpha=-p_lrs[idx_p])
                        d_norm = d_t.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                        d_t.mul_(torch.clamp((clip_rel * w0_norms[idx_p]) / d_norm, max=1.0))

                        _, _, w0 = saved_w0[idx_p]
                        p.data.copy_((w0 + d_t).to(p.dtype))
                        p.grad = None
    finally:
        with torch.no_grad():
            for p, p_orig, _ in saved_w0:
                p.data.copy_(p_orig)
                p.grad = None
        for p, rq in orig_req.items():
            p.requires_grad_(rq)

    return out, h_all


# --------------------------------------------------------------------------- Spec 8.2 Interface
class _M:
    def __init__(self, model: CopyFormerMoE, tok, device: torch.device, context: int,
                 tta_cfg: dict = None, cache_cfg: dict = None, rms_prior: dict = None):
        self.model = model
        self.tok = tok
        self.device = device
        self.context = int(context)
        self.vocab_size = int(model.c["vocab"])
        self.eos_id = int(model.c.get("eos_id", EOS_ID))
        self.bos_id = model.c.get("bos_id", None)
        self.tta_cfg = dict(tta_cfg) if tta_cfg else {"enabled": False}
        self.cache_cfg = dict(cache_cfg) if cache_cfg else {"enabled": False}
        self.rms_prior = rms_prior
        self.rope_dim = int(model.c.get("rope_dim", int(model.c["head_dim"]) // 2))
        self._rope_T = 0
        self._cos = None
        self._sin = None
        self._ensure_rope(max(4096, self.context))
        self.role_tbl = build_vocab_role_tables(tok, self.vocab_size, self.bos_id, self.eos_id)
        _, _, self.canon_lut, self.raw_to_esc, _ = build_transducer_conjugate_tables(tok, self.vocab_size)

    def _ensure_rope(self, n: int):
        if n > self._rope_T:
            new_T = max(n, self._rope_T * 2, 4096)
            self._cos, self._sin = rope_tables(new_T, self.rope_dim, float(self.model.c["rope_theta"]), self.device)
            self._rope_T = new_T

    def encode(self, text: str) -> list:
        if isinstance(self.tok, CopyTikTok):
            return self.tok.encode(text)
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list) -> str:
        if isinstance(self.tok, CopyTikTok):
            return self.tok.decode(ids)
        return self.tok.decode(ids, skip_special_tokens=False)

    def token_offsets(self, text: str) -> list:
        if isinstance(self.tok, CopyTikTok):
            return self.tok.token_offsets(text)
        return self.tok.encode(text, add_special_tokens=False).offsets

    def _logits_1d(self, ids_1d: torch.Tensor) -> torch.Tensor:
        T = int(ids_1d.numel())
        if T == 0:
            return torch.empty((0, self.vocab_size), dtype=torch.float32, device=self.device)
        self._ensure_rope(T)
        ids_1d = ids_1d.to(device=self.device, dtype=torch.long)
        ids_np = ids_1d.detach().cpu().numpy().astype(np.int32, copy=False)
        cu, mx, pos_ids, doc_keep = doc_boundaries_and_pos(ids_1d.unsqueeze(0), eos_id=self.eos_id)

        tta_on = bool(self.tta_cfg.get("enabled", False)) and float(self.tta_cfg.get("lr", 0.0)) > 0.0
        cache_on = bool(self.cache_cfg.get("enabled", False))
        need_role = tta_on or cache_on or self.model.use_suffix_copy

        w_np = reset_np = state_after = None
        if need_role:
            w_np, reset_np, state_after = compute_causal_role_and_reset(
                ids_np,
                self.role_tbl,
                w_tool_call=float(self.tta_cfg.get("w_tool_call", 1.50)),
                w_think_ident=float(self.tta_cfg.get("w_think_ident", 0.35)),
                w_think_other=float(self.tta_cfg.get("w_think_other", 0.15)),
                w_tool_ident=float(self.tta_cfg.get("w_tool_ident", 0.70)),
                w_tool_other=float(self.tta_cfg.get("w_tool_other", 0.35)),
                w_user=float(self.tta_cfg.get("w_user", 0.50)),
                w_reply=float(self.tta_cfg.get("w_reply", 0.50)),
            )

        copy_ids_t = copy_feats_t = None
        if self.model.use_suffix_copy:
            ci_np, cf_np = causal_suffix_match_np(
                ids_np, self.canon_lut, self.raw_to_esc, state_after,
                eos_id=self.eos_id, bos_id=-1 if self.bos_id is None else int(self.bos_id),
            )
            copy_ids_t = torch.from_numpy(ci_np).to(device=self.device, dtype=torch.int32)
            copy_feats_t = torch.from_numpy(cf_np).to(device=self.device, dtype=torch.float32)

        if tta_on:
            out, h = run_causal_chunked_tta(
                self.model, ids_1d, pos_ids, doc_keep, self._cos, self._sin,
                w_np, reset_np, self.tta_cfg, rms_prior=self.rms_prior,
                copy_ids_t=copy_ids_t, copy_feats_t=copy_feats_t,
            )
        else:
            with torch.no_grad():
                cos = self._cos.index_select(0, pos_ids)
                sin = self._sin.index_select(0, pos_ids)
                h = self.model.hidden(ids_1d, cos, sin, doc_keep, cu, mx, copy_ids_t, copy_feats_t)
                W = self.model.lm_head.weight.to(h.dtype)
                cb_all = self.model.compute_copy_bias(h, copy_feats_t) if self.model.use_suffix_copy else None
                out = torch.empty((T, self.vocab_size), dtype=torch.float32, device=self.device)
                for i in range(0, T, 4096):
                    e_i = min(T, i + 4096)
                    lg = (h[i:e_i] @ W.t()).float()
                    if cb_all is not None and copy_ids_t is not None:
                        lg = apply_copy_bias_logits(lg, copy_ids_t[i:e_i], cb_all[i:e_i])
                    out[i:e_i] = lg

        if cache_on:
            doc_ids = torch.cumsum((~doc_keep).to(torch.long), dim=0)
            role_w_t = torch.from_numpy(w_np).to(device=self.device, dtype=torch.float32)
            out = apply_continuous_cache(out, h, ids_1d, doc_ids, self.cache_cfg, role_w=role_w_t)
        return out

    def logits(self, x) -> torch.Tensor:
        if isinstance(x, torch.Tensor):
            if x.dim() == 2:
                B, T = x.shape
                if B == 1:
                    return self._logits_1d(x[0]).unsqueeze(0)
                return torch.stack([self._logits_1d(x[b]) for b in range(B)], dim=0)
            if x.dim() == 1:
                return self._logits_1d(x)
            raise ValueError(f"Expected 1D or 2D tensor, got shape {tuple(x.shape)}")
        t = torch.as_tensor(x, dtype=torch.long, device=self.device)
        if t.dim() == 2:
            return torch.stack([self._logits_1d(t[b]) for b in range(t.shape[0])], dim=0)
        return self._logits_1d(t)


def load(ckpt_dir: str):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(os.path.join(ckpt_dir, "config.json"), "r", encoding="utf-8") as f:
        c = json.load(f)
    m = CopyFormerMoE(c).to(dev)
    sd = torch.load(os.path.join(ckpt_dir, "model.pt"), map_location=dev, weights_only=True)
    m.load_state_dict(sd, strict=True)
    if dev.type == "cuda":
        m = m.to(torch.bfloat16)
        # Keep expert_bias in fp32 for exact routing thresholds
        for blk in m.layers:
            blk.register_buffer("expert_bias", blk.expert_bias.float())
    m.eval()

    ct_path = os.path.join(ckpt_dir, "copy_tiktok.json")
    if os.path.isfile(ct_path):
        tok = CopyTikTok.load(ct_path)
    else:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(resolve_tokenizer_path())

    tta_cfg = {"enabled": False}
    tta_path = os.path.join(ckpt_dir, "tta_cfg.json")
    if os.path.isfile(tta_path):
        with open(tta_path, "r", encoding="utf-8") as f:
            tta_cfg = json.load(f)

    cache_cfg = {"enabled": False}
    cache_path = os.path.join(ckpt_dir, "cache_cfg.json")
    if os.path.isfile(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            cache_cfg = json.load(f)

    rms_prior = None
    rms_path = os.path.join(ckpt_dir, "tta_rms.pt")
    if os.path.isfile(rms_path):
        rms_prior = torch.load(rms_path, map_location="cpu", weights_only=True)

    return _M(m, tok, dev, int(c.get("seq_len", 32768)), tta_cfg=tta_cfg, cache_cfg=cache_cfg, rms_prior=rms_prior)
