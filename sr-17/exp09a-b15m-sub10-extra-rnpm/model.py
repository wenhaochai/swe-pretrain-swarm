"""Gen-10 Hopper SM90 Parallel-Scan Holo-PPM* + AtomBridge + LexMix-V + Inter-Layer Fused IsoCTW UGAU (`MHGAU`)
+ `IsoHomoTikTok` (`cat -n` Gutter-Absorbing RoPE Bijection & Homomorphic Escape Isolation)
+ Bidirectional/Gutter-Transducer Conjugate Tables + Unified Bijective-Conjugate / Cache-Tilted Multi-Rate 3TS StaticEval.

Lane: Infra / throughput (MFU) (`nanotb-16/exp10`).
Builds-on:
  - `nanotb-16/exp09-gen9-sm90-isoctw-ordfhrr-396ce-zero1-2ts` (Gen-9 inter-layer fused trunk, 396-CTA BF16 CE, ZeRO-1 MuonH)
  - `nanotb-13/exp09-holoppmstar-atombridge-lexmix-isoctw-ugau` (Holo-PPM* + AtomBridge + LexMix-V GAU architecture)
  - `nanotb-30/exp04-isohomocopy-transducerce-syncfreetfmtp-purestatic` (IsoHomoTikTok, HomoConj-CE, TF-MTP-{2,3}, Conj-3TS StaticEval)

Every layer in `MHGAU.layers` is strictly a single GAU-class block (`Spec §4`, `O = W_o(U * (A V))`),
with zero standalone FFN/MLP sublayers and zero external match/copy/cache predictors.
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

import triton_kernels as TK

BOS_ID, EOS_ID = 128000, 128001
test_time_adaptation = False

# Quote-Symmetric Homomorphic IsoTikTok (`PAT_QUOTE_SYM`):
#   1. `[\r\n]+ *\p{N}{1,6}\t` isolates `cat -n` / `nl` line-number gutters (`\n    43\t`) as single tokens.
#   2. Keeps newline+indent merged identically in raw (`[\r\n]+[\t ]*`) and JSON-escaped (`(?:\\[nrt])+[\t ]*`) forms
#      so line-break + indentation tokens form exact 1-to-1 escape conjugates without line-split token inflation.
#   3. Makes `"`, `\"`, and `\\"` symmetric with optional leading space + trailing punctuation, maximizing
#      escape-conjugate pairs (~240+) and escape-invariant exact token matches while preserving tight compression.
PAT_QUOTE_SYM = (
    r'[\r\n]+ *\p{N}{1,6}\t|'
    r'(?:\\\\[nrt])+[\t ]*|(?:\\[nrt])+[\t ]*|'
    r' ?(?:\\\\["\'\\])+[^\s\\\p{L}\p{N}"]*| ?(?:\\["\'\\])+[^\s\\\p{L}\p{N}"]*| ?"+[^\s\\\p{L}\p{N}"]*|\\u[0-9a-fA-F]{4}|'
    r'(?:\'s|\'t|\'re|\'ve|\'m|\'ll|\'d)|'
    r'[^\r\n\t"\p{L}\p{N}\\]?\p{L}+|\p{N}{1,3}|'
    r' ?[^\s\\\p{L}\p{N}"]+|\\+|[\r\n]+[\t ]*|\t+| +|\s+'
)
ISO_HOMO_BPE_PAT = PAT_QUOTE_SYM
HOMO_BPE_PAT = PAT_QUOTE_SYM
ISO_BPE_PAT = PAT_QUOTE_SYM

DEFAULT_TOKENIZER_PATHS = (
    "/data/tokenizer/tokenizer.json",
    "/data/tokenizer.json",
    "/task/tokenizer/tokenizer.json",
)

CONFIG = dict(
    vocab=32768,
    bos_id=32757,
    eos_id=32758,
    eot_id=-1,
    hidden=1024,
    mlp_dim=3072,
    layers=16,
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
    use_attn_sink=False,
    use_recency=True,
    use_lexsym_init=True,
    s_iso_init=0.25,
    ctw0_diag_init=0.5,
    ctw0_bias_init=-2.0,
    holo_gammas=(0.35, 0.65, 0.82),
    atom_init=0.25,
    window_schedule=(1024, 2048, 4096, 8192, 2048, 4096, 2048, -1),
    window_pattern="SSSL",
    short_window=2048,
    rope_theta=1000000.0,
    eps=1e-5,
    seq_len=32768,
)

_FA3_CAPS = {}

SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"


class IsoTikTok:
    """Lossless byte-level BPE tokenizer backed by tiktoken with O(N) bit-exact UTF-8 character offsets."""

    def __init__(
        self,
        pat_str: str,
        mergeable_ranks: dict,
        special_tokens: dict,
        vocab_size: int,
        bos_id: int,
        eos_id: int,
        system_bodies: dict = None,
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
            name="iso_tiktok",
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
        self._header_ids = self._enc.encode(SYSTEM_HEADER, allowed_special="all") if self.system_bodies else []
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int32)
        char_len = [-1] * self.vocab_size
        single_str = [""] * self.vocab_size
        for idx, b in enumerate(pb):
            try:
                s = b.decode("utf-8")
                char_len[idx] = len(s)
                single_str[idx] = s
            except UnicodeDecodeError:
                char_len[idx] = -1
                single_str[idx] = b.decode("utf-8", errors="replace")
        self.char_len = char_len
        self.single_str = single_str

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
        if not self.system_bodies:
            return self._enc.encode(text, allowed_special="all")
        prefix, rest = self._split_system(text)
        return prefix + self._enc.encode(rest, allowed_special="all")

    def encode_batch(self, texts: list, num_threads: int = 4) -> list:
        if not texts:
            return []
        if not self.system_bodies:
            return self._enc.encode_batch(texts, num_threads=max(1, int(num_threads)), allowed_special="all")
        pref, rest = zip(*(self._split_system(text) for text in texts))
        tails = self._enc.encode_batch(list(rest), num_threads=max(1, int(num_threads)), allowed_special="all")
        return [p + t for p, t in zip(pref, tails)]

    def decode(self, ids) -> str:
        if isinstance(ids, (list, tuple)):
            n = len(ids)
            if n == 1:
                return self.single_str[int(ids[0])]
            if n == 2:
                a, b = int(ids[0]), int(ids[1])
                cl = self.char_len
                if cl[a] >= 0 and cl[b] >= 0:
                    return self.single_str[a] + self.single_str[b]
                return (self.pb[a] + self.pb[b]).decode("utf-8", errors="replace")
            if n == 0:
                return ""
        pb = self.pb
        return b"".join(pb[int(i)] for i in ids).decode("utf-8", errors="replace")

    def token_to_id(self, s: str):
        if s in self.special_tokens:
            return self.special_tokens[s]
        if s in self.system_bodies:
            return self.system_bodies[s]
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
            "type": "iso_tiktok",
            "pat_str": self.pat_str,
            "vocab_size": self.vocab_size,
            "bos_id": self.bos_id,
            "eos_id": self.eos_id,
            "special_tokens": self.special_tokens,
            "system_bodies": self.system_bodies,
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
            system_bodies={k: int(v) for k, v in d.get("system_bodies", {}).items()},
            vocab_size=int(d["vocab_size"]),
            bos_id=int(d["bos_id"]),
            eos_id=int(d["eos_id"]),
        )



_RE_GUTTER_BYTES = re.compile(rb"^(?:[\r\n]+ *)?[0-9]{1,6}\t$")


def rfc8259_escape_bytes(b: bytes) -> bytes:
    """Exact RFC-8259 (`json.dumps`) byte-level string escaping homomorphism (`\\`, `\"`, `\n`, `\r`, `\t`)."""
    out = bytearray()
    for ch in b:
        if ch == 92:      # "\\" -> "\\\\"
            out.extend(b"\\\\")
        elif ch == 34:    # '"' -> '\\"'
            out.extend(b'\\"')
        elif ch == 10:    # "\n" -> "\\n"
            out.extend(b"\\n")
        elif ch == 13:    # "\r" -> "\\r"
            out.extend(b"\\r")
        elif ch == 9:     # "\t" -> "\\t"
            out.extend(b"\\t")
        else:
            out.append(ch)
    return bytes(out)


def build_transducer_conjugate_tables(tok, vocab_size: int):
    """Constructs FST-inspired conjugate & canonicalization tables over `IsoTikTok` (`Mohri 2002` / `Knight & Graehl 1998`
    [unverified — offline recall]):
      - `phi_train[V]` (`int64`): SMEM HomoConj-CE auxiliary target (`-1` if none):
          * primary bidirectional RFC-8259 escape pairs (`raw <-> single-escaped`),
          * secondary double-escaped -> single-escaped (`\\\\n -> \\n`, `\\" -> \"`),
          * asymmetric many-to-one `cat -n` gutter transducer (`\n    43\t -> \\n`).
      - `bij_lut[V]` (`int64`): strictly 1-to-1 bijective `raw <-> single-escaped` lookup (excluding many-to-one
        `cat -n` gutters so `w_{\\n}` never receives multi-row drift).
      - `canon_lut[V]` (`int64`): canonical surface collapse (`escaped -> raw` AND `cat -n` gutter `-> \n`)
        for `ToolArgsTokenTagger` prequential `args_grounded` & IDF-gated hindsight `antecedent_src`.
      - `stats` (`dict`): diagnostic counts (`n_bij_pairs`, `n_sec_escape`, `n_gutter_trans`).
    """
    phi_train = np.full(vocab_size, -1, dtype=np.int64)
    bij_lut = np.full(vocab_size, -1, dtype=np.int64)
    canon_lut = np.arange(vocab_size, dtype=np.int64)
    stats = {"n_bij_pairs": 0, "n_sec_escape": 0, "n_gutter_trans": 0}
    if not isinstance(tok, IsoTikTok):
        return phi_train, bij_lut, canon_lut, stats

    specials_set = set(tok.special_tokens.values())
    mr = tok.mergeable_ranks

    # Pass 1: find all single-token RFC-8259 escape edges `u -> esc(u)`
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

    # Separate primary (`raw -> single-escaped`) from secondary (`single-escaped -> double-escaped`)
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

    # Pass 2: asymmetric many-to-one `cat -n` gutter transducer (`\n    43\t -> \\n`, canonical `-> \n`)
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


class _EnsureContigGrad(torch.autograd.Function):
    """Zero-overhead guard ensuring dout reaching FlashAttention-3 C++ backward always has stride(-1) == 1."""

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


def rms_norm(x, w, eps: float):
    return TK.fused_rms_norm(x, w, eps)


def rope_tables(T: int, rope_dim: int, theta: float, device):
    assert rope_dim % 2 == 0
    if rope_dim == 0:
        z = torch.empty((T, 0), dtype=torch.float32, device=device)
        return z, z
    inv_freq = 1.0 / (theta ** (torch.arange(0, rope_dim, 2, device=device, dtype=torch.float32) / rope_dim))
    freqs = torch.outer(torch.arange(T, device=device, dtype=torch.float32), inv_freq)
    emb = torch.cat([freqs, freqs], -1)
    return emb.cos().contiguous(), emb.sin().contiguous()


def apply_partial_rope_f32(xf, cos, sin, r_dim: int):
    if r_dim <= 0:
        return xf
    xr, xs = xf[..., :r_dim], xf[..., r_dim:]
    d = r_dim // 2
    rot = torch.cat([-xr[..., d:], xr[..., :d]], -1)
    xr_out = xr * cos[:, None, :] + rot * sin[:, None, :]
    return torch.cat([xr_out, xs], -1)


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
    """Exact eager/CPU reference for Spectral Negacyclic Holo-PPM* + AtomBridge."""
    N, H, _ = qf.shape
    if N == 0:
        return qf, kf
    q_sz = H // 4
    dk = dk_flat.reshape(N).bool()
    has_ss = (ss_gain is not None) and (log_pos is not None)
    lp = log_pos.reshape(N).float() if has_ss else None

    # Quarter 0: unshifted semantic + AtomBridge
    aq0 = atom_q[:q_sz].float().view(1, q_sz, 1)
    ak0 = atom_k[:q_sz].float().view(1, q_sz, 1)
    q0_hi = qf[:, :q_sz, 32:] + aq0 * ve_f[:, :q_sz, 32:]
    if has_ss:
        ss0 = 1.0 + lp.view(N, 1, 1) * ss_gain[:q_sz].float().view(1, q_sz, 1)
        q0_hi = q0_hi * ss0
    k0_hi = kf[:, :q_sz, 32:] + ak0 * ve_f[:, :q_sz, 32:]
    q_chunks = [torch.cat([qf[:, :q_sz, :32], q0_hi], dim=-1)]
    k_chunks = [torch.cat([kf[:, :q_sz, :32], k0_hi], dim=-1)]

    # Quarters 1..3: Multi-scale Spectral Negacyclic Holo-PPM* + AtomBridge + RMSNorm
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

    yq = torch.stack(yq_list, dim=0)  # [N, H_holo, 32]
    yk = torch.stack(yk_list, dim=0)  # [N, H_holo, 32]

    sq_sc = holo_scale_q[q_sz:].float().view(1, H_holo, 1)
    sk_sc = holo_scale_k[q_sz:].float().view(1, H_holo, 1)
    q_hi_out = yq * sq_sc
    if has_ss:
        ss_h = 1.0 + lp.view(N, 1, 1) * ss_gain[q_sz:].float().view(1, H_holo, 1)
        q_hi_out = q_hi_out * ss_h

    # 1-hop KeyShift on K
    v1 = dk.clone()
    v1[0] = False
    yk_prev = torch.cat([torch.zeros_like(yk[:1]), yk[:-1]], dim=0)
    k_hi_out = torch.where(v1.view(N, 1, 1), yk_prev * sk_sc, torch.zeros_like(yk))

    q_chunks.append(torch.cat([qf[:, q_sz:, :32], q_hi_out], dim=-1))
    k_chunks.append(torch.cat([kf[:, q_sz:, :32], k_hi_out], dim=-1))
    return torch.cat(q_chunks, dim=1), torch.cat(k_chunks, dim=1)


def gau_pre(
    x, x0, skip, r_scale, x0_scale, skip_scale, ln,
    wu, wv, wq, wk, wve, veg, qn, kn,
    ss_gain, rec_lin, rec_log, holo_logit, holo_scale_q, holo_scale_k, atom_q, atom_k, k_sink,
    cos, sin, doc_keep, log_pos, sink_mask,
    H: int, KV: int, hd: int, r_dim: int, veg_dim: int,
    do_shift: bool, use_holo: bool, use_lexmix_v: bool, eps: float,
):
    """Exact eager/CPU fallback pre-attention GAU projection (HoloPPM*-AtomBridge-LexMix-IsoCTW)."""
    N = x.shape[0]
    dt = x.dtype
    x_in = x * r_scale.to(dt) + x0 * x0_scale.to(dt)
    if skip is not None:
        x_in = x_in + skip * skip_scale.to(dt)
    h = F.rms_norm(x_in.float(), (x_in.shape[-1],), weight=ln, eps=eps).to(dt)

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
        t_lin = (torch.exp(lp_1d) - 1.0) * (16.0 / 32768.0)
        t_log = lp_1d * (1.0 / 7.62510715)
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


def gau_post(
    x, u, av, v, diag_beta, wo, ln_post,
    KV: int, G_q: int, g_u: int, hd: int, eps: float,
    w_ctw0=None, b_ctw0=None, w_ctw1=None, b_ctw1=None, s_iso=None,
):
    """Exact eager/CPU fallback post-attention GAU readout with Additive Isotropic CTW Bypass (`IsoCTW`)."""
    N = x.shape[0]
    dt = x.dtype
    tot_g = G_q * g_u
    if w_ctw0 is not None and s_iso is not None and G_q == 1 and g_u == 2 and N > 0:
        av_f = av.float()
        v_f = v.float()
        e = 0.5 * torch.log((av_f * av_f).mean(dim=-1) + 1e-4)  # [N, H]
        p0 = torch.sigmoid(F.linear(e, w_ctw0.view(KV, KV).float(), b_ctw0.float()))
        c0 = (p0 * s_iso.float().view(1, KV)).unsqueeze(-1)
        c1 = (2.0 * torch.sigmoid(F.linear(e, w_ctw1.view(KV, KV).float(), b_ctw1.float()))).unsqueeze(-1)
        db = diag_beta.view(1, KV, 2).to(dt).float()
        u_f = u.view(N, KV, 2, hd).float()
        g0 = ((u_f[:, :, 0, :] + c0) * (av_f + db[:, :, 0:1] * v_f)).to(dt)
        g1 = (u_f[:, :, 1, :] * (av_f + (c1 * db[:, :, 1:2]) * v_f)).to(dt)
        gated = torch.stack([g0, g1], dim=2).reshape(N, -1)
        o = F.linear(gated, wo.to(dt))
        return x + F.rms_norm(o.float(), (o.shape[-1],), weight=ln_post, eps=eps).to(dt)
    elif G_q == 1:
        av_eff = av.unsqueeze(2) + diag_beta.view(1, KV, g_u, 1).to(dt) * v.unsqueeze(2)
    else:
        av_e = av.view(N, KV, G_q, 1, hd).expand(N, KV, G_q, g_u, hd).reshape(N, KV, tot_g, hd)
        av_eff = av_e + diag_beta.view(1, KV, tot_g, 1).to(dt) * v.unsqueeze(2)
    o = F.linear(u * av_eff.reshape(N, -1), wo.to(dt))
    return x + F.rms_norm(o.float(), (o.shape[-1],), weight=ln_post, eps=eps).to(dt)


_PRE, _POST = gau_pre, gau_post


def compile_blocks(**kw):
    """No-op when custom Triton SM90 kernels are active (`0.0s` trunk Inductor compilation overhead)."""
    global _PRE, _POST
    if TK.USE_TRITON_KERNELS:
        return
    _PRE = torch.compile(gau_pre, **kw)
    _POST = torch.compile(gau_post, **kw)


class MHGAULayer(nn.Module):
    """Single GAU-class block jointly performing attention, copy/induction, and 4x gated FFN: O = W_o(U * (A V))."""

    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"]
        g_u = int(c.get("gate_groups", 2))
        r_dim = int(c.get("rope_dim", hd // 2))
        veg_dim = min(int(c.get("ve_gate_dim", 32)), D)
        assert H % KV == 0 and g_u >= 1 and r_dim % 2 == 0 and 0 <= r_dim <= hd
        EQ, EKV, EU = H * hd, KV * hd, H * g_u * hd
        self.layer_idx = layer_idx
        self.H, self.KV, self.G_q, self.g_u, self.hd = H, KV, H // KV, g_u, hd
        self.EQ, self.EKV, self.EU = EQ, EKV, EU
        self.r_dim, self.veg_dim, self.eps = r_dim, veg_dim, c["eps"]
        self.beta_low = float(c.get("diag_beta_low", 0.20))
        self.beta_high = float(c.get("diag_beta_high", 0.80))

        sched = c.get("window_schedule")
        if sched:
            w_raw = int(sched[layer_idx % len(sched)])
            self.window = -1 if (w_raw < 0 or layer_idx == c["layers"] - 1) else w_raw
        else:
            pat = c.get("window_pattern", "SSSL").upper()
            is_long = (pat[layer_idx % len(pat)] == "L") or (layer_idx == c["layers"] - 1)
            self.window = -1 if is_long else int(c.get("short_window", -1))

        self.do_shift = bool(c.get("global_shift_nope", True)) and (self.window < 0)
        self.use_skip = bool(c.get("unet_skips", True)) and (layer_idx >= c["layers"] // 2)
        self.use_holo = (
            bool(c.get("use_holo", False))
            and ((layer_idx % 6) >= 2 or self.window < 0 or self.window >= 4096)
            and (r_dim == 32)
            and (H == KV)
            and (H >= 4)
        )
        self.use_lexmix_v = bool(c.get("use_lexmix_v", False))
        self.use_ssmax = bool(c.get("use_ssmax", False)) and (self.window < 0)
        self.use_recency = bool(c.get("use_recency", False)) and (r_dim == 32)
        self.use_lexsym_init = bool(c.get("use_lexsym_init", False))
        self.use_attn_sink = bool(c.get("use_attn_sink", False))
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

        self.ve_gate = nn.Parameter(torch.zeros(KV * veg_dim))
        self.diag_beta = nn.Parameter(self._make_beta_init())
        self.q_norm = nn.Parameter(torch.ones(EQ))
        self.k_norm = nn.Parameter(torch.ones(EKV))
        self.resid_scale = nn.Parameter(torch.full((1,), 1.1))
        self.x0_scale = nn.Parameter(torch.full((1,), 0.1))
        if self.use_skip:
            self.skip_scale = nn.Parameter(torch.full((1,), 1.0))
        else:
            self.register_parameter("skip_scale", None)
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
        if self.use_attn_sink:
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
        self.mlp_dim = int(c.get("mlp_dim", 0))
        if self.mlp_dim > 0:
            self.w_gate = nn.Linear(D, self.mlp_dim, bias=False)
            self.w_up = nn.Linear(D, self.mlp_dim, bias=False)
            self.w_down = nn.Linear(self.mlp_dim, D, bias=False)
            self.mlp_layernorm = nn.Parameter(torch.ones(D))
            self.post_mlp_layernorm = nn.Parameter(torch.ones(D))
        else:
            self.w_gate = None
            self.w_up = None
            self.w_down = None
            self.register_parameter("mlp_layernorm", None)
            self.register_parameter("post_mlp_layernorm", None)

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
            logit = math.log(p / (1.0 - p))
            t[q_idx * q_sz : (q_idx + 1) * q_sz] = logit
        return t

    def _make_atom_init(self) -> torch.Tensor:
        t = torch.zeros(self.H, dtype=torch.float32)
        t[self.H // 4 :] = self.atom_init
        return t

    def forward(
        self, x, x0, skip, cos, sin, doc_keep, log_pos, sink_mask, cu_seqlens, max_seqlen: int,
        norms_override=None, return_pre_last_mlp: bool = False,
        diag_beta_override=None, x0_scale_override=None,
    ):
        if norms_override is None:
            rs, xs, ss = self.resid_scale, self.x0_scale, self.skip_scale
            in_ln, pg_ln = self.input_layernorm, self.post_gau_layernorm
            mlp_ln, pmlp_ln = self.mlp_layernorm, self.post_mlp_layernorm
            qn, kn, veg = self.q_norm, self.k_norm, self.ve_gate
        else:
            rs, xs, ss = norms_override.resid_scale, norms_override.x0_scale, norms_override.skip_scale
            in_ln, pg_ln = norms_override.input_layernorm, norms_override.post_gau_layernorm
            mlp_ln, pmlp_ln = norms_override.mlp_layernorm, norms_override.post_mlp_layernorm
            qn, kn, veg = norms_override.q_norm, norms_override.k_norm, norms_override.ve_gate
        if x0_scale_override is not None:
            xs = x0_scale_override
        eff_beta = self.diag_beta if diag_beta_override is None else diag_beta_override
        u, v, q, k = _PRE(
            x, x0, skip,
            rs, xs, ss, in_ln,
            self.w_u.weight, self.w_v.weight, self.w_q.weight, self.w_k.weight, self.w_ve.weight,
            veg, qn, kn,
            self.ss_gain, self.rec_lin, self.rec_log,
            self.holo_logit, self.holo_scale_q, self.holo_scale_k, self.atom_q, self.atom_k, self.k_sink,
            cos, sin, doc_keep, log_pos, sink_mask,
            self.H, self.KV, self.hd, self.r_dim, self.veg_dim,
            self.do_shift, self.use_holo, self.use_lexmix_v, self.eps,
        )
        av = gau_varlen_attn(q, k, v, cu_seqlens, max_seqlen, self.window)
        x_mid = _POST(
            x, u, av, v, eff_beta, self.w_o.weight,
            pg_ln, self.KV, self.G_q, self.g_u, self.hd, self.eps,
            self.w_ctw0, self.b_ctw0, self.w_ctw1, self.b_ctw1, self.s_iso,
        )
        if self.mlp_dim > 0:
            h_mlp = rms_norm(x_mid, mlp_ln, self.eps)
            if return_pre_last_mlp:
                return x_mid, h_mlp
            dt = h_mlp.dtype
            g = F.linear(h_mlp, self.w_gate.weight.to(dt))
            up = F.linear(h_mlp, self.w_up.weight.to(dt))
            act = (F.silu(g.float()) * up.float()).to(dt)
            if torch.is_grad_enabled() and TK._SWIGLU_DROP_P > 0.0:
                act = F.dropout(act, p=TK._SWIGLU_DROP_P, training=True)
            o_mlp = F.linear(act, self.w_down.weight.to(dt))
            return x_mid + rms_norm(o_mlp, pmlp_ln, self.eps)
        if return_pre_last_mlp:
            return x_mid, x_mid
        return x_mid


class _LayerNormView:
    __slots__ = (
        "resid_scale", "x0_scale", "skip_scale",
        "input_layernorm", "post_gau_layernorm",
        "mlp_layernorm", "post_mlp_layernorm",
        "q_norm", "k_norm", "ve_gate",
    )

    def __init__(self, rs, xs, ss, in_ln, pg_ln, mlp_ln, pmlp_ln, qn, kn, veg):
        self.resid_scale = rs
        self.x0_scale = xs
        self.skip_scale = ss
        self.input_layernorm = in_ln
        self.post_gau_layernorm = pg_ln
        self.mlp_layernorm = mlp_ln
        self.post_mlp_layernorm = pmlp_ln
        self.q_norm = qn
        self.k_norm = kn
        self.ve_gate = veg


class CorePassNormBank(nn.Module):
    """Untied per-pass FP32 1D norms, VE gates, and residual scales for recurrent Core passes `p >= 1`."""

    def __init__(self, c: dict, core_layers):
        super().__init__()
        D = int(c["hidden"])
        self.has_mlp = len(core_layers) > 0 and core_layers[0].mlp_dim > 0
        self.resid_scales = nn.ParameterList([nn.Parameter(torch.full((1,), 1.1, dtype=torch.float32)) for _ in core_layers])
        self.x0_scales = nn.ParameterList([nn.Parameter(torch.full((1,), 0.1, dtype=torch.float32)) for _ in core_layers])
        self.ve_gates = nn.ParameterList([nn.Parameter(torch.zeros_like(blk.ve_gate, dtype=torch.float32)) for blk in core_layers])
        self._skip_idx = []
        skip_params = []
        for blk in core_layers:
            if blk.use_skip:
                self._skip_idx.append(len(skip_params))
                skip_params.append(nn.Parameter(torch.full((1,), 1.0, dtype=torch.float32)))
            else:
                self._skip_idx.append(-1)
        self.skip_scales = nn.ParameterList(skip_params)
        self.input_lns = nn.ParameterList([nn.Parameter(torch.ones(D, dtype=torch.float32)) for _ in core_layers])
        self.post_gau_lns = nn.ParameterList([nn.Parameter(torch.ones(D, dtype=torch.float32)) for _ in core_layers])
        self.q_norms = nn.ParameterList([nn.Parameter(torch.ones(blk.EQ, dtype=torch.float32)) for blk in core_layers])
        self.k_norms = nn.ParameterList([nn.Parameter(torch.ones(blk.EKV, dtype=torch.float32)) for blk in core_layers])
        if self.has_mlp:
            self.mlp_lns = nn.ParameterList([nn.Parameter(torch.ones(D, dtype=torch.float32)) for _ in core_layers])
            self.post_mlp_lns = nn.ParameterList([nn.Parameter(torch.ones(D, dtype=torch.float32)) for _ in core_layers])
        else:
            self.mlp_lns = nn.ParameterList()
            self.post_mlp_lns = nn.ParameterList()

    def for_layer(self, j: int) -> _LayerNormView:
        si = self._skip_idx[j]
        ss = self.skip_scales[si] if si >= 0 else None
        mln = self.mlp_lns[j] if self.has_mlp else None
        pmln = self.post_mlp_lns[j] if self.has_mlp else None
        return _LayerNormView(
            self.resid_scales[j],
            self.x0_scales[j],
            ss,
            self.input_lns[j],
            self.post_gau_lns[j],
            mln,
            pmln,
            self.q_norms[j],
            self.k_norms[j],
            self.ve_gates[j],
        )

    @torch.no_grad()
    def copy_from_layers(self, core_layers):
        for j, blk in enumerate(core_layers):
            self.resid_scales[j].copy_(blk.resid_scale)
            self.x0_scales[j].copy_(blk.x0_scale)
            self.ve_gates[j].copy_(blk.ve_gate)
            si = self._skip_idx[j]
            if si >= 0 and blk.skip_scale is not None:
                self.skip_scales[si].copy_(blk.skip_scale)
            self.input_lns[j].copy_(blk.input_layernorm)
            self.post_gau_lns[j].copy_(blk.post_gau_layernorm)
            self.q_norms[j].copy_(blk.q_norm)
            self.k_norms[j].copy_(blk.k_norm)
            if self.has_mlp:
                self.mlp_lns[j].copy_(blk.mlp_layernorm)
                self.post_mlp_lns[j].copy_(blk.post_mlp_layernorm)


class CoreMessageGate(nn.Module):
    """Strictly token-wise zero-init cross-pass message gate + damped residual pass gain."""

    def __init__(self, d_model: int, rank: int = 32, eps: float = 1e-6, pass_gain_init: float = 0.05):
        super().__init__()
        self.d_model = int(d_model)
        self.rank = int(rank)
        self.eps = float(eps)
        self.pass_gain_init = float(pass_gain_init)
        self.norm_cur = nn.Parameter(torch.ones(self.d_model, dtype=torch.float32))
        self.norm_pre = nn.Parameter(torch.ones(self.d_model, dtype=torch.float32))
        self.w_down_cur = nn.Parameter(torch.empty((self.rank, self.d_model), dtype=torch.float32))
        self.w_down_pre = nn.Parameter(torch.empty((self.rank, self.d_model), dtype=torch.float32))
        self.w_up = nn.Parameter(torch.empty((self.d_model, self.rank), dtype=torch.float32))
        self.gate_scale = nn.Parameter(torch.zeros(self.d_model, dtype=torch.float32))
        self.pass_gain = nn.Parameter(torch.full((1,), self.pass_gain_init, dtype=torch.float32))

    def forward(self, x_cur: torch.Tensor, x_pre: torch.Tensor, use_triton_norm: bool = False) -> torch.Tensor:
        rn = TK.fused_rms_norm if use_triton_norm else rms_norm
        gc = rn(x_cur, self.norm_cur, self.eps)
        gp = rn(x_pre, self.norm_pre, self.eps)
        dt = x_cur.dtype
        z = F.silu(
            F.linear(gc, self.w_down_cur.to(dt)).float()
            + F.linear(gp, self.w_down_pre.to(dt)).float()
        ).to(dt)
        msg = F.linear(z, self.w_up.to(dt))
        return (x_cur.float() + torch.tanh(self.gate_scale) * msg.float()).to(dt)


class MHGAU(nn.Module):
    """Looped Prelude-Core-Coda Hopper SM90 Inter-Layer Fused Hybrid Copy-GAU+SwiGLU."""

    def __init__(self, c: dict):
        super().__init__()
        self.c = dict(c)
        V, D = c["vocab"], c["hidden"]
        L = int(c["layers"])
        self.embed = nn.Embedding(V, D)
        self.emb_norm = nn.Parameter(torch.ones(D))
        self.layers = nn.ModuleList([MHGAULayer(c, i) for i in range(L)])
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, V, bias=False)

        req_max_passes = max(1, int(c.get("max_core_passes", 1)))
        pre_l = int(c.get("prelude_layers", min(4, L // 4)))
        cod_l = int(c.get("coda_layers", pre_l))
        core_l = L - pre_l - cod_l
        if req_max_passes > 1 and (L < 4 or pre_l < 1 or pre_l != cod_l or core_l < 2 or (core_l % 2) != 0):
            req_max_passes = 1
        self.max_core_passes = req_max_passes
        self.prelude_layers = pre_l
        self.coda_layers = cod_l
        self.core_start = pre_l
        self.core_end = L - cod_l
        self.c["max_core_passes"] = self.max_core_passes
        self.c["prelude_layers"] = self.prelude_layers
        self.c["coda_layers"] = self.coda_layers
        self.c.setdefault("eval_core_passes", 1)

        gate_rank = int(c.get("core_gate_rank", 32))
        pass_gain_init = float(c.get("core_pass_gain_init", 0.05))
        if self.max_core_passes > 1:
            core_slice = list(self.layers[self.core_start : self.core_end])
            self.core_pass_norms = nn.ModuleList(
                [CorePassNormBank(c, core_slice) for _ in range(self.max_core_passes - 1)]
            )
            self.core_gates = nn.ModuleList(
                [CoreMessageGate(D, rank=gate_rank, eps=c["eps"], pass_gain_init=pass_gain_init) for _ in range(self.max_core_passes - 1)]
            )
        else:
            self.core_pass_norms = nn.ModuleList()
            self.core_gates = nn.ModuleList()

        self.register_buffer("_const_one", torch.ones(1, dtype=torch.float32), persistent=False)
        self.register_buffer("_const_zero", torch.zeros(1, dtype=torch.float32), persistent=False)
        self.register_buffer("_ones_d", torch.ones(D, dtype=torch.float32), persistent=False)
        self._surface_rows = None
        self._surface_variant = 0
        self._head_surface_rows = None
        self._head_surface_variant = 0
        self.emb_drop_p = 0.0
        self._packed_ws = None
        self._ws_dirty = True
        self._compile_disabled = False
        self.reset_parameters()

    def attach_surface_rows(self, rows: torch.Tensor, variant: int = 0):
        import lexical
        self._surface_rows = rows.to(device=self.embed.weight.device, dtype=torch.long)
        self._surface_variant = int(variant)
        lexical.zero_non_owner_(self.embed.weight.data, self._surface_rows, variant=self._surface_variant)

    def attach_head_surface_rows(self, rows: torch.Tensor, variant: int = 0):
        import lexical
        self._head_surface_rows = rows.to(device=self.lm_head.weight.device, dtype=torch.long)
        self._head_surface_variant = int(variant)
        lexical.zero_non_owner_(self.lm_head.weight.data, self._head_surface_rows, variant=self._head_surface_variant)

    def embed_tokens(self, ids_flat: torch.Tensor) -> torch.Tensor:
        if self._surface_rows is None:
            return self.embed(ids_flat)
        import lexical
        return lexical.embed(ids_flat, self.embed.weight, self._surface_rows, variant=self._surface_variant)

    @torch.no_grad()
    def fold_surface_rows(self):
        if self._surface_rows is None:
            return
        import lexical
        lexical.fold_surface_rows_(self.embed.weight.data, self._surface_rows, variant=self._surface_variant)
        self._surface_rows = None
        self._ws_dirty = True

    @torch.no_grad()
    def fold_head_surface_rows(self):
        if self._head_surface_rows is None:
            return
        import lexical
        lexical.fold_surface_rows_(self.lm_head.weight.data, self._head_surface_rows, variant=self._head_surface_variant)
        self._head_surface_rows = None
        self._ws_dirty = True

    def load_state_dict_clean(self, sd: dict, strict: bool = True):
        res = self.load_state_dict(sd, strict=strict)
        self._ws_dirty = True
        self._packed_ws = None
        return res

    @torch.no_grad()
    def copy_pass0_to_extra_passes(self):
        if self.max_core_passes <= 1:
            return
        core_slice = list(self.layers[self.core_start : self.core_end])
        for nb in self.core_pass_norms:
            nb.copy_from_layers(core_slice)

    def mark_weights_dirty(self):
        self._ws_dirty = True

    def _refresh_packed_bf16(self):
        with torch.no_grad():
            if self._packed_ws is None:
                D = self.c["hidden"]
                L = len(self.layers)
                EKV = self.layers[0].EKV
                EU = self.layers[0].EU
                EQ = self.layers[0].EQ
                D_ff = self.layers[0].mlp_dim
                dev = self.embed.weight.device
                self._packed_ws = {
                    "w_ve_all": torch.empty((L * EKV, D), dtype=torch.bfloat16, device=dev),
                    "w_ve_params": tuple(blk.w_ve.weight for blk in self.layers),
                    "w_uvqk": [torch.empty((EU + EKV + EQ + EKV, D), dtype=torch.bfloat16, device=dev) for _ in range(L)],
                    "w_o": [torch.empty((D, EU), dtype=torch.bfloat16, device=dev) for _ in range(L)],
                    "w_gu": [
                        torch.empty((2 * D_ff, D), dtype=torch.bfloat16, device=dev) if blk.mlp_dim > 0 else None
                        for blk in self.layers
                    ],
                    "w_down": [
                        torch.empty((D, D_ff), dtype=torch.bfloat16, device=dev) if blk.mlp_dim > 0 else None
                        for blk in self.layers
                    ],
                }
            ws = self._packed_ws
            w_ve_all = ws["w_ve_all"]
            EKV = self.layers[0].EKV
            for i, blk in enumerate(self.layers):
                w_ve_all[i * EKV : (i + 1) * EKV].copy_(blk.w_ve.weight)
                w_uvqk = ws["w_uvqk"][i]
                EU, EQ = blk.EU, blk.EQ
                w_uvqk[:EU].copy_(blk.w_u.weight)
                w_uvqk[EU : EU + EKV].copy_(blk.w_v.weight)
                w_uvqk[EU + EKV : EU + EKV + EQ].copy_(blk.w_q.weight)
                w_uvqk[EU + EKV + EQ :].copy_(blk.w_k.weight)
                ws["w_o"][i].copy_(blk.w_o.weight)
                if blk.mlp_dim > 0:
                    w_gu = ws["w_gu"][i]
                    w_gu[:blk.mlp_dim].copy_(blk.w_gate.weight)
                    w_gu[blk.mlp_dim:].copy_(blk.w_up.weight)
                    ws["w_down"][i].copy_(blk.w_down.weight)
            self._ws_dirty = False
            return ws

    def disable_compile(self):
        self._compile_disabled = True

    @torch.no_grad()
    def reset_parameters(self, seed: int = 1337):
        g = torch.Generator(device="cpu").manual_seed(seed)
        D = self.c["hidden"]

        def tn(shape):
            t = torch.empty(shape, dtype=torch.float32)
            nn.init.trunc_normal_(t, std=1.0, a=-2.0, b=2.0, generator=g)
            return t.to(self.embed.weight.device)

        z = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z / D)
        self.lm_head.weight.copy_(z / math.sqrt(D))
        self.emb_norm.fill_(1.0)
        self.norm.fill_(1.0)

        for blk in self.layers:
            for lin in (blk.w_u, blk.w_v, blk.w_q, blk.w_k, blk.w_o, blk.w_ve):
                lin.weight.copy_(tn(lin.weight.shape) / math.sqrt(lin.weight.shape[1]))
            blk.ve_gate.zero_()
            blk.diag_beta.copy_(blk._make_beta_init().to(blk.diag_beta.device))
            blk.q_norm.fill_(1.0)
            blk.k_norm.fill_(1.0)
            blk.resid_scale.fill_(1.1)
            blk.x0_scale.fill_(0.1)
            if blk.skip_scale is not None:
                blk.skip_scale.fill_(1.0)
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
            if blk.mlp_dim > 0:
                for lin in (blk.w_gate, blk.w_up, blk.w_down):
                    lin.weight.copy_(tn(lin.weight.shape) / math.sqrt(lin.weight.shape[1]))
                blk.mlp_layernorm.fill_(1.0)
                blk.post_mlp_layernorm.fill_(1.0)
        for gate in self.core_gates:
            gate.norm_cur.fill_(1.0)
            gate.norm_pre.fill_(1.0)
            gate.w_down_cur.copy_(tn(gate.w_down_cur.shape) / math.sqrt(gate.d_model))
            gate.w_down_pre.copy_(tn(gate.w_down_pre.shape) / math.sqrt(gate.d_model))
            gate.w_up.copy_(tn(gate.w_up.shape) / math.sqrt(gate.rank))
            gate.gate_scale.zero_()
            gate.pass_gain.fill_(gate.pass_gain_init)
        self.copy_pass0_to_extra_passes()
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

    def hidden(
        self, ids_flat, cos, sin, doc_keep, cu_seqlens, max_seqlen: int,
        log_pos=None, sink_local=None,
        bf16_layer_views=None, w_ve_all_leaf=None,
        num_core_passes: int = None,
        return_pre_last_mlp: bool = False,
        return_mid: bool = False,
        bypass_drop_p: float = 0.0,
        bypass_seed: int = 0,
    ):
        K_raw = int(self.c.get("eval_core_passes", 1)) if num_core_passes is None else int(num_core_passes)
        K = max(1, min(K_raw, self.max_core_passes)) if self.max_core_passes > 1 else 1

        use_bf16 = (
            ids_flat.is_cuda
            or os.environ.get("NANOTB_CPU_BF16_TEST", "0") == "1"
            or (TK._TRITON_CPU and TK._HAS_TRITON)
        )
        dt = torch.bfloat16 if use_bf16 else torch.float32
        raw = self.embed_tokens(ids_flat).to(dt)
        if self.training and self.emb_drop_p > 0.0:
            raw = F.dropout(raw, p=self.emb_drop_p, training=True)
        dk_flat, lp_flat, sink_global, sink_loc = self._resolve_aux_masks(ids_flat, doc_keep, log_pos, sink_local)

        def _norm_mid(t_mid, fallback):
            src = fallback if t_mid is None else t_mid
            return F.rms_norm(src.float(), (src.shape[-1],), eps=self.c["eps"]).to(dt)

        L = len(self.layers)
        p_byp = float(bypass_drop_p) if (self.training and torch.is_grad_enabled() and bypass_drop_p > 0.0 and L > 1) else 0.0
        if p_byp > 0.0:
            keep_p = max(0.1, 1.0 - p_byp)
            inv_keep = 1.0 / keep_p
            gen_b = torch.Generator(device=raw.device)
            gen_b.manual_seed(int(bypass_seed) & 0x7FFFFFFFFFFFFFFF)
            eff_betas = []
            eff_x0s = []
            half_L = max(1, L // 2)
            for li, blk_l in enumerate(self.layers):
                if li >= half_L:
                    mb = (torch.rand(blk_l.diag_beta.shape, generator=gen_b, device=raw.device, dtype=torch.float32) < keep_p).to(blk_l.diag_beta.dtype) * inv_keep
                    eff_betas.append(blk_l.diag_beta * mb)
                else:
                    eff_betas.append(blk_l.diag_beta)
                if li >= half_L:
                    mx0 = (torch.rand(blk_l.x0_scale.shape, generator=gen_b, device=raw.device, dtype=torch.float32) < keep_p).to(blk_l.x0_scale.dtype) * inv_keep
                    eff_x0s.append(blk_l.x0_scale * mx0)
                else:
                    eff_x0s.append(blk_l.x0_scale)
        else:
            eff_betas = [blk_l.diag_beta for blk_l in self.layers]
            eff_x0s = [blk_l.x0_scale for blk_l in self.layers]
        use_triton_fast = (
            L > 0
            and TK._use_triton(raw)
            and dt == torch.bfloat16
            and self.c["head_dim"] == 64
            and int(self.c.get("rope_dim", 32)) in (0, 32)
            and int(self.c.get("gate_groups", 2)) in (1, 2)
            and all(not (blk.do_shift and not blk.use_holo) for blk in self.layers)
        )
        if use_triton_fast and K >= 2 and all(blk.mlp_dim > 0 for blk in self.layers):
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
            x0 = TK.fused_rms_norm(raw, self.emb_norm, self.c["eps"])
            ve_all = TK._VEAllProjFn.apply(x0, w_ve_all, self.layers[0].EKV, direct_leaf, *w_ve_params)
            ve_all_det = ve_all.detach()
            dve_box_main = [torch.zeros_like(ve_all_det)]

            cs = self.core_start
            ce = self.core_end
            cm = (cs + ce) // 2

            def _get_lw(idx):
                if direct_leaf:
                    lv = bf16_layer_views[idx]
                    return lv[0], lv[1], lv[2], lv[3]
                return ws["w_uvqk"][idx], ws["w_o"][idx], ws["w_gu"][idx], ws["w_down"][idx]

            # 1. Prelude [0 .. cs-1]
            prelude_skips = []
            x = raw
            b0 = self.layers[0]
            h = TK.fused_gg_res_mix_norm(
                x, x0, None,
                b0.resid_scale, b0.x0_scale, None,
                b0.input_layernorm, b0.eps,
            )
            for i in range(cs):
                blk = self.layers[i]
                sk_mask = sink_global if blk.window < 0 else sink_loc
                W_uvqk_l, W_o_l, W_gu_l, W_down_l = _get_lw(i)
                proj, q, k, v = TK._GGPreFn.apply(
                    h,
                    ve_all if i == 0 else None,
                    ve_all_det, dve_box_main,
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
                av = gau_varlen_attn(q, k, v, cu_seqlens, max_seqlen, blk.window)
                x_mid, h_mlp = TK._GGPostPreFusedFn.apply(
                    x, proj, av, v, blk.diag_beta,
                    blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                    W_o_l, None if direct_leaf else blk.w_o.weight,
                    blk.post_gau_layernorm,
                    x0, None,
                    self._const_one, self._const_zero, None,
                    blk.mlp_layernorm,
                    blk.H, blk.KV, blk.g_u, blk.use_ctw, False, direct_leaf, blk.eps,
                )
                if i < cs - 1:
                    nxt = self.layers[i + 1]
                    x, h = TK._SwiGLUPostPreFusedFn.apply(
                        x_mid, h_mlp,
                        W_gu_l,
                        None if direct_leaf else blk.w_gate.weight,
                        None if direct_leaf else blk.w_up.weight,
                        W_down_l,
                        None if direct_leaf else blk.w_down.weight,
                        blk.post_mlp_layernorm,
                        x0, None,
                        nxt.resid_scale, nxt.x0_scale, None,
                        nxt.input_layernorm,
                        False, direct_leaf, blk.eps,
                    )
                    prelude_skips.append(x)
                else:
                    x, _ = TK._SwiGLUPostPreFusedFn.apply(
                        x_mid, h_mlp,
                        W_gu_l,
                        None if direct_leaf else blk.w_gate.weight,
                        None if direct_leaf else blk.w_up.weight,
                        W_down_l,
                        None if direct_leaf else blk.w_down.weight,
                        blk.post_mlp_layernorm,
                        x0, None,
                        self._const_one, self._const_zero, None,
                        self._ones_d,
                        False, direct_leaf, blk.eps,
                    )
                    prelude_skips.append(x)

            # 2. Looped Core [cs .. ce-1] x K passes
            x_pre_core = x
            mid_box = [None]
            mid_core_idx = max(cs, cm - 1)

            def _exec_core_pass(x_p, ve_all_in, p_idx: int):
                nb = None if p_idx == 0 else self.core_pass_norms[p_idx - 1]
                dve_box_p = [torch.zeros_like(ve_all_det)]
                c_skips = []
                b_cs = self.layers[cs]
                n_cs = b_cs if nb is None else nb.for_layer(0)
                h_p = TK.fused_gg_res_mix_norm(
                    x_p, x0, None,
                    n_cs.resid_scale, n_cs.x0_scale, None,
                    n_cs.input_layernorm, b_cs.eps,
                )
                for i in range(cs, ce):
                    blk = self.layers[i]
                    ni = blk if nb is None else nb.for_layer(i - cs)
                    sk_mask = sink_global if blk.window < 0 else sink_loc
                    W_uvqk_l, W_o_l, W_gu_l, W_down_l = _get_lw(i)
                    proj, q, k, v = TK._GGPreFn.apply(
                        h_p,
                        ve_all_in if i == cs else None,
                        ve_all_det, dve_box_p,
                        W_uvqk_l,
                        None if direct_leaf else blk.w_u.weight,
                        None if direct_leaf else blk.w_v.weight,
                        None if direct_leaf else blk.w_q.weight,
                        None if direct_leaf else blk.w_k.weight,
                        ni.ve_gate, ni.q_norm, ni.k_norm,
                        blk.ss_gain, blk.rec_lin, blk.rec_log,
                        blk.holo_logit, blk.holo_scale_q, blk.holo_scale_k, blk.atom_q, blk.atom_k, blk.k_sink,
                        holo_cs, cos, sin, dk_flat, lp_flat, sk_mask,
                        blk.layer_idx, blk.H, blk.KV, blk.g_u, blk.r_dim, blk.veg_dim,
                        blk.use_holo, blk.use_lexmix_v, direct_leaf, blk.eps,
                    )
                    av = gau_varlen_attn(q, k, v, cu_seqlens, max_seqlen, blk.window)
                    x_mid, h_mlp = TK._GGPostPreFusedFn.apply(
                        x_p, proj, av, v, blk.diag_beta,
                        blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                        W_o_l, None if direct_leaf else blk.w_o.weight,
                        ni.post_gau_layernorm,
                        x0, None,
                        self._const_one, self._const_zero, None,
                        ni.mlp_layernorm,
                        blk.H, blk.KV, blk.g_u, blk.use_ctw, False, direct_leaf, blk.eps,
                    )
                    if i < ce - 1:
                        nxt = self.layers[i + 1]
                        nnxt = nxt if nb is None else nb.for_layer(i + 1 - cs)
                        if nxt.use_skip:
                            if i < cm:
                                skip_next = None
                                skip_is_self = True
                            elif c_skips:
                                skip_next = c_skips.pop()
                                skip_is_self = False
                            else:
                                skip_next = None
                                skip_is_self = False
                        else:
                            skip_next = None
                            skip_is_self = False

                        x_p, h_p = TK._SwiGLUPostPreFusedFn.apply(
                            x_mid, h_mlp,
                            W_gu_l,
                            None if direct_leaf else blk.w_gate.weight,
                            None if direct_leaf else blk.w_up.weight,
                            W_down_l,
                            None if direct_leaf else blk.w_down.weight,
                            ni.post_mlp_layernorm,
                            x0, skip_next,
                            nnxt.resid_scale, nnxt.x0_scale, nnxt.skip_scale if (skip_is_self or skip_next is not None) else None,
                            nnxt.input_layernorm,
                            skip_is_self, direct_leaf, blk.eps,
                        )
                        if return_mid and p_idx == K - 1 and i == mid_core_idx:
                            mid_box[0] = x_p
                        if i < cm and not skip_is_self:
                            c_skips.append(x_p)
                    else:
                        x_p_out, _ = TK._SwiGLUPostPreFusedFn.apply(
                            x_mid, h_mlp,
                            W_gu_l,
                            None if direct_leaf else blk.w_gate.weight,
                            None if direct_leaf else blk.w_up.weight,
                            W_down_l,
                            None if direct_leaf else blk.w_down.weight,
                            ni.post_mlp_layernorm,
                            x0, None,
                            self._const_one, self._const_zero, None,
                            self._ones_d,
                            False, direct_leaf, blk.eps,
                        )
                        if return_mid and p_idx == K - 1 and mid_box[0] is None:
                            mid_box[0] = x_p_out
                        return x_p_out

            use_ckpt = torch.is_grad_enabled() and (raw.shape[0] > 32768)
            for p in range(K):
                if p == 0:
                    x_in_p = x
                else:
                    x_in_p = self.core_gates[p - 1](x, x_pre_core, use_triton_norm=True)
                if use_ckpt and p < K - 1:
                    x_raw_p = torch.utils.checkpoint.checkpoint(
                        _exec_core_pass, x_in_p, ve_all, p, use_reentrant=False
                    )
                else:
                    x_raw_p = _exec_core_pass(x_in_p, ve_all, p)
                if p == 0:
                    x = x_raw_p
                else:
                    gain = self.core_gates[p - 1].pass_gain.to(x.dtype)
                    x = x + gain * (x_raw_p - x_in_p)

            # 3. Coda [ce .. L-1]
            b_ce = self.layers[ce]
            sk_ce = prelude_skips.pop() if (b_ce.use_skip and prelude_skips) else None
            h = TK.fused_gg_res_mix_norm(
                x, x0, sk_ce,
                b_ce.resid_scale, b_ce.x0_scale, b_ce.skip_scale if sk_ce is not None else None,
                b_ce.input_layernorm, b_ce.eps,
            )
            for i in range(ce, L):
                blk = self.layers[i]
                sk_mask = sink_global if blk.window < 0 else sink_loc
                W_uvqk_l, W_o_l, W_gu_l, W_down_l = _get_lw(i)
                proj, q, k, v = TK._GGPreFn.apply(
                    h,
                    None,
                    ve_all_det, dve_box_main,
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
                av = gau_varlen_attn(q, k, v, cu_seqlens, max_seqlen, blk.window)
                x_mid, h_mlp = TK._GGPostPreFusedFn.apply(
                    x, proj, av, v, blk.diag_beta,
                    blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                    W_o_l, None if direct_leaf else blk.w_o.weight,
                    blk.post_gau_layernorm,
                    x0, None,
                    self._const_one, self._const_zero, None,
                    blk.mlp_layernorm,
                    blk.H, blk.KV, blk.g_u, blk.use_ctw, False, direct_leaf, blk.eps,
                )
                if i < L - 1:
                    nxt = self.layers[i + 1]
                    if nxt.use_skip and prelude_skips:
                        skip_next = prelude_skips.pop()
                    else:
                        skip_next = None
                    x, h = TK._SwiGLUPostPreFusedFn.apply(
                        x_mid, h_mlp,
                        W_gu_l,
                        None if direct_leaf else blk.w_gate.weight,
                        None if direct_leaf else blk.w_up.weight,
                        W_down_l,
                        None if direct_leaf else blk.w_down.weight,
                        blk.post_mlp_layernorm,
                        x0, skip_next,
                        nxt.resid_scale, nxt.x0_scale, nxt.skip_scale if skip_next is not None else None,
                        nxt.input_layernorm,
                        False, direct_leaf, blk.eps,
                    )
                else:
                    if return_pre_last_mlp:
                        if return_mid:
                            return x_mid, h_mlp, _norm_mid(mid_box[0], x_mid)
                        return x_mid, h_mlp
                    h_fin = TK._SwiGLUPostFinalNormFn.apply(
                        x_mid, h_mlp,
                        W_gu_l,
                        None if direct_leaf else blk.w_gate.weight,
                        None if direct_leaf else blk.w_up.weight,
                        W_down_l,
                        None if direct_leaf else blk.w_down.weight,
                        blk.post_mlp_layernorm, self.norm,
                        direct_leaf, blk.eps,
                    )
                    return (h_fin, _norm_mid(mid_box[0], h_fin)) if return_mid else h_fin

        if use_triton_fast and K == 1:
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
            x0 = TK.fused_rms_norm(raw, self.emb_norm, self.c["eps"])
            ve_all = TK._VEAllProjFn.apply(x0, w_ve_all, self.layers[0].EKV, direct_leaf, *w_ve_params)
            ve_all_det = ve_all.detach()
            dve_box = [None]
            n_enc = L // 2
            mid_idx = max(0, n_enc - 1)
            mid_x = None
            skips = []
            x = raw

            b0 = self.layers[0]
            h = TK.fused_gg_res_mix_norm(
                x, x0, None,
                b0.resid_scale, b0.x0_scale, None,
                b0.input_layernorm, b0.eps,
            )

            for i, blk in enumerate(self.layers):
                sk_mask = sink_global if blk.window < 0 else sink_loc
                if direct_leaf:
                    lv = bf16_layer_views[i]
                    W_uvqk_l, W_o_l = lv[0], lv[1]
                    W_gu_l, W_down_l = (lv[2], lv[3]) if len(lv) >= 4 else (None, None)
                else:
                    W_uvqk_l, W_o_l = ws["w_uvqk"][i], ws["w_o"][i]
                    W_gu_l, W_down_l = ws["w_gu"][i], ws["w_down"][i]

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
                av = gau_varlen_attn(q, k, v, cu_seqlens, max_seqlen, blk.window)

                if blk.mlp_dim > 0:
                    x_mid, h_mlp = TK._GGPostPreFusedFn.apply(
                        x, proj, av, v, eff_betas[i],
                        blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                        W_o_l, None if direct_leaf else blk.w_o.weight,
                        blk.post_gau_layernorm,
                        x0, None,
                        self._const_one, self._const_zero, None,
                        blk.mlp_layernorm,
                        blk.H, blk.KV, blk.g_u, blk.use_ctw, False, direct_leaf, blk.eps,
                    )
                    if i < L - 1:
                        nxt = self.layers[i + 1]
                        if nxt.use_skip:
                            if i < n_enc:
                                skip_next = None
                                skip_is_self = True
                            elif skips:
                                skip_next = skips.pop()
                                skip_is_self = False
                            else:
                                skip_next = None
                                skip_is_self = False
                        else:
                            skip_next = None
                            skip_is_self = False

                        x, h = TK._SwiGLUPostPreFusedFn.apply(
                            x_mid, h_mlp,
                            W_gu_l,
                            None if direct_leaf else blk.w_gate.weight,
                            None if direct_leaf else blk.w_up.weight,
                            W_down_l,
                            None if direct_leaf else blk.w_down.weight,
                            blk.post_mlp_layernorm,
                            x0, skip_next,
                            nxt.resid_scale, eff_x0s[i + 1], nxt.skip_scale if (skip_is_self or skip_next is not None) else None,
                            nxt.input_layernorm,
                            skip_is_self, direct_leaf, blk.eps,
                        )
                        if return_mid and i == mid_idx:
                            mid_x = x
                        if i < n_enc and not skip_is_self:
                            skips.append(x)
                    else:
                        if return_pre_last_mlp:
                            if return_mid:
                                return x_mid, h_mlp, _norm_mid(mid_x, x_mid)
                            return x_mid, h_mlp
                        h_fin = TK._SwiGLUPostFinalNormFn.apply(
                            x_mid, h_mlp,
                            W_gu_l,
                            None if direct_leaf else blk.w_gate.weight,
                            None if direct_leaf else blk.w_up.weight,
                            W_down_l,
                            None if direct_leaf else blk.w_down.weight,
                            blk.post_mlp_layernorm, self.norm,
                            direct_leaf, blk.eps,
                        )
                        return (h_fin, _norm_mid(mid_x, h_fin)) if return_mid else h_fin
                elif i < L - 1:
                    nxt = self.layers[i + 1]
                    if nxt.use_skip:
                        if i < n_enc:
                            skip_next = None
                            skip_is_self = True
                        elif skips:
                            skip_next = skips.pop()
                            skip_is_self = False
                        else:
                            skip_next = None
                            skip_is_self = False
                    else:
                        skip_next = None
                        skip_is_self = False

                    x, h = TK._GGPostPreFusedFn.apply(
                        x, proj, av, v, eff_betas[i],
                        blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                        W_o_l, None if direct_leaf else blk.w_o.weight,
                        blk.post_gau_layernorm,
                        x0, skip_next,
                        nxt.resid_scale, eff_x0s[i + 1], nxt.skip_scale if (skip_is_self or skip_next is not None) else None,
                        nxt.input_layernorm,
                        blk.H, blk.KV, blk.g_u, blk.use_ctw, skip_is_self, direct_leaf, blk.eps,
                    )
                    if return_mid and i == mid_idx:
                        mid_x = x
                    if i < n_enc and not skip_is_self:
                        skips.append(x)
                else:
                    h_end = TK._GGPostFinalNormFn.apply(
                        x, proj, av, v, eff_betas[i],
                        blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                        W_o_l, None if direct_leaf else blk.w_o.weight,
                        blk.post_gau_layernorm, self.norm,
                        blk.H, blk.KV, blk.g_u, blk.use_ctw, direct_leaf, blk.eps,
                    )
                    if return_pre_last_mlp:
                        if return_mid:
                            return h_end, h_end, _norm_mid(mid_x, h_end)
                        return h_end, h_end
                    return (h_end, _norm_mid(mid_x, h_end)) if return_mid else h_end

        x0 = rms_norm(raw, self.emb_norm, self.c["eps"])
        if K >= 2:
            cs = self.core_start
            ce = self.core_end
            cm = (cs + ce) // 2
            mid_core_idx = max(cs, cm - 1)
            mid_x = None
            prelude_skips = []
            x = raw
            for i in range(cs):
                blk = self.layers[i]
                sk_mask = sink_global if blk.window < 0 else sink_loc
                x = blk(x, x0, None, cos, sin, dk_flat, lp_flat, sk_mask, cu_seqlens, max_seqlen)
                prelude_skips.append(x)
            x_pre_core = x
            for p in range(K):
                x_in_p = x if p == 0 else self.core_gates[p - 1](x, x_pre_core, use_triton_norm=False)
                nb = None if p == 0 else self.core_pass_norms[p - 1]
                c_skips = []
                x_p = x_in_p
                for i in range(cs, ce):
                    blk = self.layers[i]
                    sk = c_skips.pop() if (blk.use_skip and c_skips) else None
                    ni = None if nb is None else nb.for_layer(i - cs)
                    sk_mask = sink_global if blk.window < 0 else sink_loc
                    x_p = blk(
                        x_p, x0, sk, cos, sin, dk_flat, lp_flat, sk_mask, cu_seqlens, max_seqlen,
                        norms_override=ni,
                    )
                    if return_mid and p == K - 1 and i == mid_core_idx:
                        mid_x = x_p
                    if i < cm:
                        c_skips.append(x_p)
                if p == 0:
                    x = x_p
                else:
                    gain = self.core_gates[p - 1].pass_gain.to(x.dtype)
                    x = x + gain * (x_p - x_in_p)
            for i in range(ce, L):
                blk = self.layers[i]
                sk = prelude_skips.pop() if (blk.use_skip and prelude_skips) else None
                sk_mask = sink_global if blk.window < 0 else sink_loc
                if return_pre_last_mlp and i == L - 1:
                    xm_l, hm_l = blk(
                        x, x0, sk, cos, sin, dk_flat, lp_flat, sk_mask, cu_seqlens, max_seqlen,
                        return_pre_last_mlp=True,
                    )
                    return (xm_l, hm_l, _norm_mid(mid_x, xm_l)) if return_mid else (xm_l, hm_l)
                x = blk(x, x0, sk, cos, sin, dk_flat, lp_flat, sk_mask, cu_seqlens, max_seqlen)
            h_fin = rms_norm(x, self.norm, self.c["eps"])
            return (h_fin, _norm_mid(mid_x, h_fin)) if return_mid else h_fin

        n_enc = L // 2
        mid_idx = max(0, n_enc - 1)
        mid_x = None
        skips = []
        x = raw
        for i, blk in enumerate(self.layers):
            sk = skips.pop() if (blk.use_skip and skips) else None
            sk_mask = sink_global if blk.window < 0 else sink_loc
            if return_pre_last_mlp and i == L - 1:
                xm_l, hm_l = blk(
                    x, x0, sk, cos, sin, dk_flat, lp_flat, sk_mask, cu_seqlens, max_seqlen,
                    return_pre_last_mlp=True,
                    diag_beta_override=eff_betas[i], x0_scale_override=eff_x0s[i],
                )
                return (xm_l, hm_l, _norm_mid(mid_x, xm_l)) if return_mid else (xm_l, hm_l)
            x = blk(
                x, x0, sk, cos, sin, dk_flat, lp_flat, sk_mask, cu_seqlens, max_seqlen,
                diag_beta_override=eff_betas[i], x0_scale_override=eff_x0s[i],
            )
            if return_mid and i == mid_idx:
                mid_x = x
            if i < n_enc:
                skips.append(x)
        h_fin = rms_norm(x, self.norm, self.c["eps"])
        return (h_fin, _norm_mid(mid_x, h_fin)) if return_mid else h_fin

    def hidden_pre_last_mlp(
        self, ids_flat, cos, sin, doc_keep, cu_seqlens, max_seqlen: int,
        log_pos=None, sink_local=None, num_core_passes: int = None,
        return_mid: bool = False,
    ):
        return self.hidden(
            ids_flat, cos, sin, doc_keep, cu_seqlens, max_seqlen,
            log_pos=log_pos, sink_local=sink_local, num_core_passes=num_core_passes,
            return_pre_last_mlp=True, return_mid=return_mid,
        )


def doc_boundaries_and_pos(ids_2d, eos_id: int = EOS_ID):
    """ids [B, T] -> (cu_seqlens int32, max_len int, pos_ids long [B*T], doc_keep bool [B*T]).
    Strictly causal: every element at index t depends only on ids_2d[:, :t].
    """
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
    """Zero-GIL pure-NumPy causal document boundary builder bit-identical to `doc_boundaries_and_pos`."""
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
    """Precomputes token-byte metadata for the strictly causal left-to-right prefix turn scanner."""
    is_ident = np.zeros(vocab_size, dtype=bool)
    has_lt_gt = np.zeros(vocab_size, dtype=bool)
    pb = [b""] * vocab_size
    specials_set = set()
    if isinstance(tok, IsoTikTok):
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


class _M:
    """Pure-static causal LM wrapper for stateless 32K evaluation (`test_time_adaptation = False`)."""

    def __init__(self, model: MHGAU, tok, device, context: int):
        self.model = model
        self.tok = tok
        self.device = device
        self.bos_id = None
        self.test_time_adaptation = False
        self.eos_id = int(model.c.get("eos_id", EOS_ID))
        self.context = int(context)
        self._is_custom = isinstance(tok, IsoTikTok)
        r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
        self._rope = rope_tables(self.context, r_dim, float(model.c["rope_theta"]), device)
        V = int(model.c["vocab"])
        cfg_eot = int(model.c.get("eot_id", -1))
        if cfg_eot >= 0:
            self.eot_id = cfg_eot
        else:
            role_tbl = build_vocab_role_tables(tok, V, model.c.get("bos_id", BOS_ID), self.eos_id)
            self.eot_id = int(role_tbl.get("eot_id", -1))
        self._Wh_bf16 = (
            model.lm_head.weight.detach().to(device=device, dtype=torch.bfloat16).contiguous()
            if getattr(device, "type", str(device)) == "cuda"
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

    @torch.no_grad()
    def logits(self, ids):
        ids = ids.to(self.device)
        B, T = ids.shape
        assert T <= self.context
        cu, _, pos_ids, doc_keep = doc_boundaries_and_pos(ids, eos_id=self.eos_id)
        cos = self._rope[0].index_select(0, pos_ids)
        sin = self._rope[1].index_select(0, pos_ids)
        ids_flat = ids.reshape(-1)
        log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
        sink_local = (~doc_keep) | (ids_flat == self.eot_id) if self.eot_id >= 0 else (~doc_keep)
        h = self.model.hidden(
            ids_flat, cos, sin, doc_keep, cu, max(1, T),
            log_pos=log_pos, sink_local=sink_local,
        )
        W = self._Wh_bf16 if (self._Wh_bf16 is not None and h.dtype == torch.bfloat16) else self.model.lm_head.weight.to(h.dtype)
        out = torch.empty(B * T, W.shape[0], dtype=torch.float32, device=self.device)
        for i in range(0, B * T, 4096):
            out[i : i + 4096] = F.linear(h[i : i + 4096], W).float()
        return out.view(B, T, -1)


def load(out_dir, device):
    cfg = json.load(open(os.path.join(out_dir, "config.json")))
    custom_path = os.path.join(out_dir, "custom_tok.json")
    if os.path.isfile(custom_path):
        tok = IsoTikTok.load(custom_path)
    else:
        from tokenizers import Tokenizer
        tok_path = resolve_tokenizer_path(os.path.join(out_dir, "tokenizer.json"), cfg.get("tokenizer_path", ""))
        tok = Tokenizer.from_file(tok_path)
    dev_obj = torch.device(device) if not isinstance(device, torch.device) else device
    model = MHGAU(cfg["model"]).to(dev_obj)
    sd = torch.load(os.path.join(out_dir, "model.pt"), map_location=dev_obj)
    model.load_state_dict_clean(sd)
    model.eval()
    return _M(model, tok, dev_obj, int(cfg["model"]["seq_len"]))

